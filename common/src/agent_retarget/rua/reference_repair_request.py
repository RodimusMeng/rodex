"""Return a witnessed diagnosis to its RUA1 owner, without approving a reference.

Transfer of DexAgent's stage repair notes: the caller receives the actual current
inputs and reason, rather than making the hand worker compensate for scene errors.
"""
from pathlib import Path
from agent_retarget.common import dump,digest
from .program import Tool,ToolFeedbackError
from .observe import obj


class UpstreamRepairRequired(ToolFeedbackError):
    def __init__(self,request,adapter,parent,work):
        super().__init__('Witnessed upstream RUA1 repair required: '+str(request))
        self.request=request;self.adapter=adapter;self.parent=parent;self.work=Path(work)


class RepairRequest:
    def __init__(self,current,output,*,estimated_objects,image_paths=None,witness_receipts=None):
        self.current=current;self.output=Path(output);self.estimated_objects=estimated_objects;self.pending=None
        self.image_paths=image_paths;self.witness_receipts=witness_receipts

    def request(self,owner,object_ids,image_handles,diagnosis):
        ids=set(map(str,self.current['adapter'].sample()['object_ids']))
        seen_ids = set(object_ids)
        scene_entities = []
        if owner == 'scene_geometry' and seen_ids - ids and self.current.get('parent'):
            from agent_retarget.retarget.source_bundle import inspection_scene_context

            _, context = inspection_scene_context(self.current['parent'])
            known = {row['object_id'] for row in context['estimated_environment_objects']}
            if seen_ids - ids <= known:
                scene_entities = [identity for identity in object_ids if identity in known]
                object_ids = [identity for identity in object_ids if identity in ids]
        if (owner not in ('estimated_object_pose','scene_geometry','source_frame_conversion')
                or not set(object_ids)<=ids or not image_handles or not diagnosis.strip()):
            raise ToolFeedbackError('Name the responsible owner, actual tracked IDs or registered scene IDs, '
                                    'received original image handles and a concrete observed diagnosis')
        if owner=='estimated_object_pose' and not self.estimated_objects:
            raise ToolFeedbackError('Original object annotations are immutable; diagnose import/frame/tool errors instead')
        self.pending=dict(owner=owner,object_ids=object_ids,image_handles=image_handles,diagnosis=diagnosis,
            motion_sha256=digest(self.current['adapter'].motion_path),
            geometry_sha256=digest(self.current['adapter'].geometry_path),reference_accepted=False,
            required_next='Outer RUA1 repairs this responsible estimate, retains current hand work, then repeats current-version multiview and target-hand checks.')
        if scene_entities:
            self.pending['scene_entity_ids'] = list(dict.fromkeys(scene_entities))
        return dict(request_recorded=True,reference_accepted=False,return_state='upstream_repair_required')

    def verify(self,seen):
        if self.pending is None:
            return False, (
                'For a witnessed scene, estimated object pose or source-frame defect, call '
                'request_upstream_reference_repair with the original image handles, then return '
                'upstream_repair_required. If the defect is in the hand trajectory, stay working '
                'and use plan_operation_revision for the current hand state.'
            )
        received={r['image_handle'] for r in seen}
        if not set(self.pending['image_handles'])<=received:
            return False,'Receive the original observation images in a model request before routing their diagnosis.'
        source=self.current['adapter']
        if self.pending['motion_sha256']!=digest(source.motion_path) or self.pending['geometry_sha256']!=digest(source.geometry_path):
            return False,'Reference changed after diagnosis; inspect and diagnose its current version.'
        if self.image_paths is not None:
            from .evidence_bridge import packet_from_receipts
            self.pending['evidence_packet']=packet_from_receipts(seen,self.image_paths,self.pending['image_handles'],
                receipts=self.witness_receipts(),source_version=dict(motion_sha256=self.pending['motion_sha256'],
                geometry_sha256=self.pending['geometry_sha256']))
        self.output.parent.mkdir(parents=True,exist_ok=True);dump(self.output,self.pending)
        return True,'Witnessed repair diagnosis handed to the outer RUA1 owner; reference NOT accepted.'

    def tool(self):
        return Tool('request_upstream_reference_repair','Return actual witnessed object-pose, scene or source-frame defects to the responsible outer RUA1 owner. Retains current hand arrays and diagnosis, ends this hand-only workbench without approval, and lets the same RUA1 correct its scene/object estimate. Never change measured camera K/E or compensate by moving hands.',
            self.request,obj(dict(owner=dict(enum=['estimated_object_pose','scene_geometry','source_frame_conversion']),
                object_ids=dict(type='array',items=dict(type='string')),image_handles=dict(type='array',minItems=1,items=dict(type='string')),
                diagnosis=dict(type='string',minLength=1))),dict(type='object'))
