"""Run a read-only kinematics intake using an already verified Prelude handoff."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from agent_retarget.common import digest, dump
from .observe import obj
from .prelude_semantic_handoff import SourceOperation
from .program import Tool
from .session import run


def verify_readback(plan, handoff, output):
    output=Path(output)
    binding=plan.get('source_task_card',handoff['inputs']['source_task_card'])
    operation=SourceOperation(binding,plan['manifest'])
    motion=handoff['outputs']['MOTION.npz']
    seen_nodes=set()
    seen_motion=set()
    node_reader=operation.tools(('kinematics',))[0]

    def read_node(phase_id=None):
        result=node_reader.function(phase_id)
        if phase_id is not None:
            seen_nodes.add(phase_id)
        return result

    def read_motion(phase_id):
        phase=operation.node(phase_id,('kinematics',))['phase']
        if digest(motion['path'])!=motion['sha256']:
            raise ValueError('The rough trajectory changed after Prelude publication')
        with np.load(motion['path'],allow_pickle=False) as package:
            clock=package['source_time_s']
            times=np.asarray(operation.clock)
            indices=np.searchsorted(clock,times)
            if (np.any(indices>=len(clock)) or not np.array_equal(clock[indices],times)):
                raise ValueError('The rough trajectory does not cover the source task clock')
            frames=[phase['start'],(phase['start']+phase['end'])//2,phase['end']]
            samples=[]
            for frame in sorted(set(frames)):
                i=indices[frame]
                samples.append(dict(source_frame=frame,source_time_s=float(clock[i]),
                    object_poses=package['object_transforms'][i].tolist(),
                    wrists={side:package[side+'_wrist_positions'][i].tolist()
                            for side in handoff['active_hands']}))
            answer=dict(phase_id=phase_id,motion_sha256=motion['sha256'],source_frames=len(times),
                        object_ids=package['object_ids'].tolist(),samples=samples)
        seen_motion.add(phase_id)
        return answer

    def accept(value,_images):
        phase=value['phase_id']
        accepted=(phase in seen_nodes and phase in seen_motion and value['motion_sha256']==motion['sha256']
                  and value['task_card_sha256']==binding['sha256'])
        return accepted,'Read the semantic node and motion for the same phase before reporting their two hashes.'

    text=dict(type='string',minLength=1)
    schema=obj(dict(phase_id=text,task_card_sha256=text,motion_sha256=text,summary=text))
    result=run(stage='reference.kinematic_handoff_intake',output=output/'session',
        context=dict(source_operation=operation.overview()),
        instructions='Read one concrete operation node from the verified Prelude handoff and inspect its full-clock '
                     'rough trajectory samples. Return both hashes for that same phase and a succinct description '
                     'of the source motion using the actual tool outputs. This intake has read-only tools.',
        tools=[replace(node_reader,function=read_node),
               Tool('read_coarse_motion','Sample the exact versioned hand and object trajectory at the selected node.',
                    read_motion,obj(dict(phase_id=text)),dict(type='object'))],
        output_schema=schema,accept=accept,image_records=list,image_paths=lambda _:[],max_rounds=3)
    dump(output/'INTAKE.json',dict(status=result['status'],model_calls=result['model_calls'],
         read_nodes=sorted(seen_nodes),read_motion=sorted(seen_motion),result=result.get('value'),
         kinematic_optimization_executed=False,dynamics_executed=False))
    return result
