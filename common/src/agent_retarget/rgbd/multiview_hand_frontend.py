"""Isolated full-backbone RGB hand perception; no original motion-label reader."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    for key in ('binding','motion','source','weights','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--source-id',required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--indices',type=int,nargs='+')
    args=parser.parse_args()
    from .hand_landmarks import HandLandmarks
    from agent_retarget.rua.hand_multiview import observe
    # Only the clock/object channels are needed for frame-range verification.
    # Original MANO, original hand geometry and interaction labels are never read.
    with np.load(args.motion,allow_pickle=False) as z:
        motion={name:z[name].copy() for name in ('source_time_s','frame_ids','object_transforms','world_from_source') if name in z.files}
    source=SimpleNamespace(original_source_id=args.source_id,dataset='OakInk2',motion=motion,
        record={},additional_original_inputs={'calibrated_observation_source.json':str(args.binding.resolve())})
    estimator=HandLandmarks(args.source,args.weights,args.device)
    observe(source,estimator,args.output,args.indices)


if __name__=='__main__':main()
