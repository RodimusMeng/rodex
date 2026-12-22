"""Bind depth-independent calibrated hand estimates to the same RGB and K/E.

Adding estimated depth does not invalidate image-only triangulation. This rule
checks its actual producer receipt instead of assigning legacy WiLoR flags.
"""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest
from . import observations
from .rgbd_contract import intrinsics_at


def multiview_binding(manifest_path,hand_path,hand):
    if hand.get('depth_independent_multiview') is not True or hand.get('metric_depth_used') is not False:
        raise ValueError('Explicit depth-independent calibrated estimate required')
    if (hand.get('source')!='estimated' or hand.get('mano_or_mocap_truth_loaded') is not False
            or hand.get('object_truth_loaded') is not False
            or hand.get('truth_boxes_used',False) is not False
            or hand.get('robot_world_alignment_applied',False) is not False):
        raise ValueError('Multiview reference must be estimated-only in its source camera')
    hand_path,manifest_path=Path(hand_path),Path(manifest_path)
    path=hand_path.parent/'MULTIVIEW_MEASUREMENTS.json';receipt=json.loads(path.read_text())
    if receipt.get('output_sha256')!=digest(hand_path):raise ValueError('Calibrated hand producer output changed')
    originals=[]
    for name,signature in receipt['input_sha256'].items():
        # Every input belongs to the original image/calibration workbench, not
        # an arbitrary path inferred from a filename near the new depth output.
        if digest(name)!=signature:raise ValueError('Calibrated hand producer input changed')
        if signature==hand.get('input_manifest_sha256'):originals.append(Path(name))
    if len(originals)!=1:raise ValueError('Exactly one original RGB source binding required')
    original=originals[0];a,b=observations.load(original),observations.load(manifest_path)
    from .monocular_geometry import assert_same_rgb
    assert_same_rgb(original,manifest_path)
    if (hand.get('camera')!=a['camera'] or a['sequence_id']!=b['sequence_id']
            or a['camera'].get('T_world_camera')!=b['camera'].get('T_world_camera')
            or any(not np.array_equal(intrinsics_at(a,i),intrinsics_at(b,i)) for i in range(len(a['frames'])))):
        raise ValueError('Calibrated hand/source camera parameters changed')
    if ([f['source_time_s'] for f in hand['frames']]!=[f['source_time_s'] for f in a['frames']]
            or len(receipt['frames'])!=len(a['frames'])):
        raise ValueError('Calibrated hand source clock changed')
    return path
