"""RUA observation substage over full RGB/optional Depth input.

Its result identifies visible objects and interaction intervals for subsequent
perception tools. It is not a reconstructed scene, executable reference, or
completed RUA1 task. No manually supplied box, hand side or object ID is needed.
"""
import argparse
from pathlib import Path

from agent_retarget.rgbd.observation_tools import ObservationTools
from .program import Tool
from .session import run


def obj(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def output_contract(count,duration):
    frame=dict(type='integer',minimum=0,maximum=count-1)
    evidence=dict(type='array',minItems=1,uniqueItems=True,items=frame)
    return obj(dict(state=dict(enum=['observing','ready']),
        objects=dict(type='array',items=obj(dict(handle=dict(type='string',pattern='^object_[0-9]+$'),
            description=dict(type='string',minLength=1),frame_index=frame,
            box_xyxy=dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1)),
            evidence_frames=evidence))),
        intervals=dict(type='array',items=obj(dict(start_s=dict(type='number',minimum=0,maximum=duration),
            end_s=dict(type='number',minimum=0,maximum=duration),description=dict(type='string',minLength=1),
            hands=dict(type='array',uniqueItems=True,items=dict(enum=['left','right','unknown'])),evidence_frames=evidence))),
        unresolved=dict(type='array',items=dict(type='string')),
        next_perception_steps=dict(type='array',items=dict(type='string'))))


def observe(manifest,output,*,prompt=None,max_rounds=4,max_queries=4,max_frames=32,resume=False,
            resume_source_package=None,additional_tools=(),additional_context=None,terminal_guard=None,
            before_model_call=None,observation_summary=None,max_transport_retries=2,
            additional_image_records=None,additional_image_paths=None,observation_ready=None,reserve_source_frames=None,
            resume_tools=False,session_output=None,continuation_from=None,continuation_evidence=None,role_transport_allowance=0,completion_policy=None,before_new_batch=None,next_batch_rounds=None,observation_tools_output=None,on_images_received=None,
            reviewed_operation=None):
    output=Path(output).resolve()
    if observation_tools_output is not None and not resume_tools:
        raise ValueError('Derived observation tool state is only valid for explicitly restored tools')
    tool_output=Path(observation_tools_output).resolve() if observation_tools_output is not None else output/'tools'
    providers=ObservationTools(manifest,tool_output,prompt=prompt,max_queries=max_queries,max_frames=max_frames,resume=(resume or resume_tools))
    if observation_ready is not None:observation_ready(providers)
    def inspect_frames(indices,reason):
        if reserve_source_frames is not None:reserve_source_frames(indices,commit=False)
        result=providers.inspect_frames(indices,reason)
        if reserve_source_frames is not None and not result.get('reused_prior_query'):
            reserve_source_frames(indices,commit=True)
        return result
    def image_records():
        return providers.image_records()+(additional_image_records() if additional_image_records else [])
    def image_paths(handles):
        extra={r['image_handle'] for r in (additional_image_records() if additional_image_records else [])}
        return [(additional_image_paths([h]) if h in extra else providers.broker_images([h]))[0] for h in handles]
    context=providers.context()
    if additional_context is not None:
        if set(context)&set(additional_context):raise ValueError('Additional direct source context cannot replace original observation fields')
        context={**context,**additional_context}
    semantic_tools=[]
    if reviewed_operation is not None:
        from .prelude_semantic_handoff import SourceOperation

        operation=SourceOperation(reviewed_operation, manifest)
        context['reviewed_source_operation']=operation.overview()
        semantic_tools=operation.tools(('tracking',),inspect=inspect_frames)
        operation_tasks=None
    else:
        from .operation_task import make_session_hooks

        operation_tasks=make_session_hooks(manifest, context, output/'operation_task', providers.image_records)
    contract=output_contract(context['frame_count'],context['source_duration_s'])
    tool=Tool('inspect_frames','Read original source RGB and available registered depth. Indices address the complete source; reason names the evidence question.',
              inspect_frames,
              obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,
                                    items=dict(type='integer',minimum=0,maximum=context['frame_count']-1)),reason=dict(type='string',minLength=1))),
              dict(type='object'))
    def accept(value,seen):
        if value['state']!='ready':return False,'Observation continues; inspect actual evidence and revise the program.'
        if not value['objects'] or not value['intervals']:
            return False,'Identify visible manipulated objects and source interaction intervals before leaving observation.'
        indices={i for r in seen for i in (r.get('frame_indices') or ([r['frame_index']] if 'frame_index' in r else []))}
        if not {0,context['frame_count']-1}<=indices:
            return False,'Observe both source endpoints and the full timeline before describing the whole demonstration.'
        if len({o['handle'] for o in value['objects']})!=len(value['objects']):
            return False,'Object handles must be distinct.'
        for row in value['objects']+value['intervals']:
            if not set(row['evidence_frames'])<=indices:
                return False,'Cite only frames actually attached to a model request, not newly requested unseen images.'
        for row in value['objects']:
            if row['frame_index'] not in indices or row['frame_index'] not in row['evidence_frames']:
                return False,'A seed region must cite its own observed frame.'
            x0,y0,x1,y1=row['box_xyxy']
            if x1<=x0 or y1<=y0:return False,'Object image region is degenerate.'
        for row in value['intervals']:
            if row['end_s']<=row['start_s']:return False,'Interaction interval duration must be positive.'
        if terminal_guard is not None:
            accepted,reason=terminal_guard(value,seen)
            if not accepted:return False,reason
        return True,'Observation hypothesis ready for perception tools; geometry and physical feasibility remain unverified.'
    result=run(operation_tasks=operation_tasks,stage='reference.observation',context=context,tools=[tool,*semantic_tools,*additional_tools],output_schema=contract,
        instructions=('Observe the full demonstration for retargeting. First request a full-timeline overview including both endpoints. '
            'Then use further frame requests only to answer named unresolved questions. RGB-only input is valid; when depth is present '
            'use its measured/estimated attribution and numeric values. Do not invent missing calibration/depth. '
            'Identify visible manipulated objects and their seed boxes in a frame where each is visible; the seed need not be frame zero. '
            'Use object_0, object_1 etc as local handles, no dataset category IDs. Boxes are normalized to the original RGB pane, excluding the header/depth pane. '
            'Describe visible interaction intervals and supporting surfaces in the descriptions. Anatomical handedness may remain unknown; no default right hand. '
            'This stage produces observation hypotheses and requested next perception operations, not task success, GT motion or executable controls. '
            'After an inspect_frames call, return state observing and let the next model request inspect its attached images. '
            'Every program must return all output fields; empty lists are valid while observing. '
            'Do not spend requests to improve a score; there are no evaluator results here.'),
        output=(Path(session_output).resolve() if session_output else output/'session'),accept=accept,on_images_received=on_images_received,image_records=image_records,
        image_paths=image_paths,max_rounds=max_rounds,resume=resume,
        resume_source_package=resume_source_package,before_model_call=before_model_call,
        max_transport_retries=max_transport_retries,continuation_from=continuation_from,
        continuation_evidence=continuation_evidence,role_transport_allowance=role_transport_allowance,completion_policy=completion_policy,before_new_batch=before_new_batch,next_batch_rounds=next_batch_rounds)
    if observation_summary is not None:observation_summary(image_records())
    if operation_tasks is not None:
        result['operation_task']=operation_tasks['book'].receipt()
    else:
        result['reviewed_source_operation']=dict(reviewed_operation)
    if result.get('operation_task') or reviewed_operation is not None:
        from .operation_task import write as write_task_result
        write_task_result((Path(session_output).resolve() if session_output else output/'session')/'SESSION.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prompt')
    parser.add_argument('--max-rounds',type=int,default=4)
    parser.add_argument('--resume-transport',action='store_true')
    parser.add_argument('--resume-source-package',type=Path)
    args=parser.parse_args()
    import json
    print(json.dumps(observe(args.manifest,args.output,prompt=args.prompt,max_rounds=args.max_rounds,
        resume=args.resume_transport,resume_source_package=args.resume_source_package),indent=2))
