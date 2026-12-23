"""Bind a visual estimate to its existing kinematic candidate and source images.

Only the same owner may revise an estimate. This module cannot schedule another
role, modify a scene, accept a candidate, or replace a measured pose.
"""
from pathlib import Path
from agent_retarget.common import dump,digest
from .program import Tool,ToolFeedbackError
from .observe import obj


class EstimateCorrection(ToolFeedbackError):
    def __init__(self,request,adapter,parent,work):
        super().__init__('Local kinematic correction: '+str(request))
        self.request=request;self.adapter=adapter;self.parent=parent;self.work=Path(work)


class EstimateEvidence:
    def __init__(self,current,output,*,estimated_objects,image_paths=None,witness_receipts=None):
        self.current=current;self.output=Path(output);self.estimated_objects=estimated_objects;self.pending=None
        self.image_paths=image_paths;self.witness_receipts=witness_receipts

    def request(self,owner,object_ids,image_handles,diagnosis):
        ids=set(map(str,self.current['adapter'].sample()['object_ids']))
        if (owner not in ('estimated_object_pose', 'source_frame_conversion')
                or not set(object_ids) <= ids or not image_handles or not diagnosis.strip()):
            raise ToolFeedbackError('Use tracked object IDs, received images and a concrete visual discrepancy.')
        if owner == 'estimated_object_pose' and (not object_ids or not self.estimated_objects):
            raise ToolFeedbackError('Only estimated poses may change. Keep measured object tracks fixed.')
        self.pending=dict(owner=owner,object_ids=object_ids,image_handles=image_handles,diagnosis=diagnosis,
            motion_sha256=digest(self.current['adapter'].motion_path),
            geometry_sha256=digest(self.current['adapter'].geometry_path),reference_accepted=False,
            required_next='Revise the eligible estimate on this same candidate. Keep hand work and original observations.')
        return dict(evidence_recorded=True,reference_accepted=False,return_state='estimate_correction')

    def verify(self,seen):
        if self.pending is None:
            return False, 'Bind an observed estimate discrepancy with note_estimate_correction or continue editing the hand.'
        received={r['image_handle'] for r in seen}
        if not set(self.pending['image_handles'])<=received:
            return False,'Receive the original observation images in a model request before using the observation.'
        source=self.current['adapter']
        if self.pending['motion_sha256']!=digest(source.motion_path) or self.pending['geometry_sha256']!=digest(source.geometry_path):
            return False,'Reference changed after diagnosis; inspect and diagnose its current version.'
        if self.image_paths is None or self.witness_receipts is None:
            return False, 'The original image evidence has no matching delivery.'
        if self.image_paths is not None:
            from .evidence_bridge import packet_from_receipts
            self.pending['evidence_packet']=packet_from_receipts(seen,self.image_paths,self.pending['image_handles'],
                receipts=self.witness_receipts(),source_version=dict(motion_sha256=self.pending['motion_sha256'],
                geometry_sha256=self.pending['geometry_sha256']))
        self.output.parent.mkdir(parents=True,exist_ok=True);dump(self.output,self.pending)
        return True,'Evidence retained for the same kinematic candidate. No reference accepted.'

    def tool(self):
        return Tool('note_estimate_correction',
            'Bind an estimated pose or source conversion issue to received originals on this candidate. '
            'Keep the hand reference and scene. Use estimate_correction for a local revision.',
            self.request,obj(dict(owner=dict(enum=['estimated_object_pose','source_frame_conversion']),
                object_ids=dict(type='array',items=dict(type='string')),image_handles=dict(type='array',minItems=1,items=dict(type='string')),
                diagnosis=dict(type='string',minLength=1))),dict(type='object'))


def mutable_estimates(record):
    field = record.get("reference_authority", {}).get("fields", {}).get("object_reference", {})
    return (record.get("estimated_only") is True and field.get("origin") == "attributed_estimate"
            and field.get("source_read_only") is False and not field.get("published_read_only")
            and not record.get("given_original_initialization"))


def corrected_poses(motion, record, adjustments):
    """Apply explicit residuals in the calibrated source frame to a detached estimate."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    if not mutable_estimates(record) or not adjustments:
        raise ToolFeedbackError("Only original-image estimates are editable. Keep measured tracks fixed.")
    ids = list(map(str, motion["object_ids"]))
    poses = motion["object_transforms"].copy()
    if len(set(ids)) != len(ids) or poses.shape != (len(motion["source_time_s"]), len(ids), 4, 4):
        raise ToolFeedbackError("Ambiguous visual track identity or motion clock.")
    touched = set()
    for row in adjustments:
        name, frame = row["object_id"], row["motion_row"]
        if (name not in ids or type(frame) is not int or not 0 < frame < len(poses)
                or (name, frame) in touched):
            raise ToolFeedbackError("Use an existing object once per motion row. Preserve the signed initial pose.")
        touched.add((name, frame))
        delta = np.asarray(row["translation_m"], dtype=float)
        turn = np.asarray(row["rotation_vector_rad"], dtype=float)
        if (delta.shape != (3,) or turn.shape != (3,) or not np.isfinite([delta, turn]).all()):
            raise ToolFeedbackError("Use finite three-component translation and rotation residuals.")
        pose = poses[frame, ids.index(name)]
        pose[:3, 3] += delta
        pose[:3, :3] = Rotation.from_rotvec(turn).as_matrix() @ pose[:3, :3]
        if not np.isfinite(pose).all():
            raise ToolFeedbackError("The visual estimate must remain finite.")
    return poses
