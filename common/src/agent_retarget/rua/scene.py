"""RUA geometry substage: observe, fit finite hypotheses, inspect real feedback.

The agent can revise reconstruction hypotheses, not physics or check thresholds.
A passed scene is an input to trajectory construction, never task completion.
"""
from pathlib import Path
import json

from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.scene_geometry import fit_cuboid
from agent_retarget.rgbd.scene_surfaces import fit_surfaces
from agent_retarget.rgbd.scene_completion import complete_surfaces
from agent_retarget.rgbd.visual_evidence import digest, write
from .program import Tool
from .session import run
from .observe import obj


def reconstruct(manifest,gravity,observation,output,*,max_rounds=6,resume=False,resume_source_package=None):
    manifest,gravity,observation,output=map(lambda p:Path(p).resolve(),(manifest,gravity,observation,output))
    previous=json.loads(observation.read_text())
    if previous.get('status')!='stage_complete' or previous.get('stage')!='reference.observation':
        raise ValueError('Completed source observation required')
    binding=json.loads((observation.parent.parent/'tools/INPUT_BINDING.json').read_text())
    if binding['manifest_sha256']!=digest(manifest):raise ValueError('Observation belongs to another source')
    observations=ObservationTools(manifest,output/'observations',
        prompt='Reconstruct the visible static support geometry for the complete demonstrated manipulation.',max_queries=4,max_frames=32,resume=resume)
    g=json.loads(gravity.read_text())
    if g['source_manifest_sha256']!=digest(manifest):raise ValueError('Gravity belongs to another source')
    context=observations.context()
    context.update(observation_hypothesis=previous['value'],
        gravity_estimate=dict(up_direction_camera=g['direction_camera'],
            source=g.get('authority',g.get('provider')),cross_frame_deviation_deg=g.get('p95_sample_direction_deviation_deg'),
            schema=g['schema'],supplied_frame_precedes_model_estimates=g['schema']=='dex-calibrated-frame-gravity-v1'),
        mutable_objects=['New static-scene geometry hypotheses in this stage'],
        immutable_objects=['Raw RGB/Depth','Source clock','Gravity estimate','Physics','Evaluation standards'],
        available_geometry_family='Measured planar faces; cuboids; separate closed convex components with explicit inferred hidden planes. A visible face is not a complete support object.',
        maximum_geometry_candidates=3,phase='Geometry substage of reference construction; no controls produced yet')
    point=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1))
    frame=dict(type='integer',minimum=0,maximum=context['frame_count']-1)
    region=obj(dict(frame_index=frame,polygon=dict(type='array',minItems=3,maxItems=12,items=point)))
    edge=obj(dict(frame_index=frame,endpoints=dict(type='array',minItems=2,maxItems=2,items=point)))
    candidates={};overlays={};seen=set();counter=0

    def register_candidate(handle,folder,result):
        candidates[handle]=result
        rows=json.loads((folder/'OVERLAYS.json').read_text())
        for number,row in enumerate(rows):
            key=f'{handle}_overlay_{number}'
            if digest(folder/row['path'])!=row['sha256']:raise ValueError('Saved scene overlay changed')
            overlays[key]=dict(path=folder/row['path'],record=dict(frame_index=row['frame_index'],
                source_time_s=next(frame['source_time_s'] for frame in observations.image_records() if frame['frame_index']==row['frame_index']),
                image_handle=key,image_sha256=row['sha256'],kind='estimated_scene_overlay',scene_handle=handle))

    if resume:
        from agent_retarget.rgbd.scene_geometry import validate_scene
        saved=json.loads((output/'session/SESSION.json').read_text())
        if saved['status']!='infrastructure_or_transport_error':raise ValueError('Only a terminated transport failure can resume')
        budget=output/'CANDIDATE_BUDGET.json'
        counter=json.loads(budget.read_text())['used'] if budget.exists() else 0
        if not 0<=counter<=3:raise ValueError('Invalid saved scene budget')
        for round_record in saved['rounds']:
            for call in round_record['execution'].get('tool_calls',[]):
                if call['name'] not in ('fit_static_cuboid','fit_measured_faces','complete_support') or not call['feedback']['ok']:continue
                result=call['feedback']['value'];handle=result['scene_handle'];folder=output/'candidates'/handle
                if int(handle.removeprefix('scene_'))>=counter:raise ValueError('Saved scene exceeds consumed budget')
                if json.loads((folder/'TOOL_RESULT.json').read_text())!=result:raise ValueError('Saved scene differs from actual tool feedback')
                validate_scene(folder/'SCENE.json',require_consistent=False)
                register_candidate(handle,folder,result)
        seen.update(r['frame_index'] for r in observations.image_records())

    def generate(provider,arguments,indices,reason):
        nonlocal counter
        if counter>=3:raise ValueError('Declared reconstruction candidate budget exhausted')
        if not set(indices)<=seen:
            raise ValueError('Use source frames already seen by the model, not unseen requests')
        handle=f'scene_{counter:03d}';counter+=1
        folder=output/'candidates'/handle;folder.parent.mkdir(exist_ok=True)
        write(output/'CANDIDATE_BUDGET.json',dict(used=counter,maximum=3))
        result=provider(output=folder,**arguments)
        result['geometry_description']=json.loads((folder/'SCENE.json').read_text())['supports']
        result.update(scene_handle=handle,reason=reason)
        register_candidate(handle,folder,result)
        write(folder/'TOOL_RESULT.json',result)
        return result

    def fit_static_cuboid(regions,top_edges,hidden_depth_ratio,reason):
        return generate(fit_cuboid,dict(manifest=manifest,gravity=gravity,regions=regions,
            top_edges=top_edges,hidden_depth_ratio=hidden_depth_ratio),
            [r['frame_index'] for r in regions+top_edges],reason)

    def fit_measured_faces(patches,reason):
        return generate(fit_surfaces,dict(manifest=manifest,gravity=gravity,patches=patches),
            [r['frame_index'] for p in patches for r in p['regions']],reason)

    def complete_support(scene_handle,solids,reason):
        if scene_handle not in candidates:
            raise ValueError('Unknown measured scene')
        folder=output/'candidates'/scene_handle
        indices=[r['frame_index'] for r in json.loads((folder/'OVERLAYS.json').read_text())]
        return generate(complete_surfaces,dict(scene_path=folder/'SCENE.json',solids=solids),indices,reason)

    def records():
        raw=observations.image_records();seen.update(row['frame_index'] for row in raw)
        return raw+[value['record'] for value in overlays.values()]

    def paths(handles):
        result=[]
        for handle in handles:
            if handle in overlays:
                row=overlays[handle]
                if digest(row['path'])!=row['record']['image_sha256']:raise ValueError('Scene overlay changed')
                result.append(row['path'])
            else:result.extend(observations.broker_images([handle]))
        return result

    contract=obj(dict(state=dict(enum=['working','ready']),scene_handle=dict(type=['string','null']),explanation=dict(type='string')))
    if not resume:
        contract['properties']['support_scope'] = {'enum':['horizontal_support_only','functional_boundary_or_structure',None]}
        contract['required'].append('support_scope')
    elif (output/'session/OUTPUT_CONTRACT.json').is_file():
        contract = json.loads((output/'session/OUTPUT_CONTRACT.json').read_bytes())
    tools=[Tool('inspect_frames','Inspect original RGB and registered metric Depth; frame coordinates exclude the evidence header and Depth pane.',observations.inspect_frames,
        obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('fit_static_cuboid','Fit visible front-plane polygons and visible top-edge endpoints to metric Depth; complete the unseen rear extent by depth/width ratio. Returns full-source measured-depth conflicts and overlay images for the next model round. No object motion or physics scores are used.',fit_static_cuboid,
        obj(dict(regions=dict(type='array',minItems=1,maxItems=8,items=region),top_edges=dict(type='array',minItems=1,maxItems=8,items=edge),
            hidden_depth_ratio=dict(type='number',minimum=.1,maximum=4),reason=dict(type='string',minLength=1))),dict(type='object'))]
    patch=obj(dict(regions=dict(type='array',minItems=1,maxItems=8,items=region),evidence=dict(type='string',minLength=1)))
    vector=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))
    plane=obj(dict(outward_normal_camera=vector,point_camera_m=vector,evidence=dict(type='string',minLength=1)))
    solid=obj(dict(measured_faces=dict(type='array',minItems=1,maxItems=4,uniqueItems=True,items=dict(type='string')),
        surface_face=dict(type='string'),hidden_planes=dict(type='array',minItems=1,maxItems=12,items=plane),
        evidence=dict(type='string',minLength=1)))
    tools.extend([
        Tool('fit_measured_faces','Fit visible planar face regions to original registered Depth; no axis-alignment assumption. Returns IDs, camera-space normals, vertices and residuals. Thin observed patches are measurements, not complete support objects.',
             fit_measured_faces,obj(dict(patches=dict(type='array',minItems=1,maxItems=4,items=patch),reason=dict(type='string',minLength=1))),dict(type='object')),
        Tool('complete_support','Close a measured scene using separate convex solids. Each solid selects measured_faces (patch IDs) and a surface_face; measured planes remain fixed. Hidden planes use outward normals and metric camera points: normal dot (x-point)<=0 is the solid interior. Infer hidden extent from observed RGB shape/occlusion, not object trajectories or outcomes. Keep separated components separate to preserve gaps. HiGHS and Qhull solve the bounded intersection; no automatic enclosing box. Original full-source depth check and shared three-candidate budget apply.',
             complete_support,obj(dict(scene_handle=dict(type='string'),solids=dict(type='array',minItems=1,maxItems=4,items=solid),reason=dict(type='string',minLength=1))),dict(type='object'))])

    def accept(value,images):
        handle=value['scene_handle']
        if value['state']!='ready':return False,'Continue using observed evidence and actual numerical tool feedback.'
        if handle not in candidates:return False,'Return an actual generated scene handle.'
        record=json.loads((output/'candidates'/handle/'SCENE.json').read_text())
        if record.get('geometry_family')=='measured_planar_patches':
            from agent_retarget.rgbd.scene_geometry import horizontal_work_plane
            if not horizontal_work_plane(output/'candidates'/handle/'SCENE.json',value.get('support_scope')):
                return False,'For simple horizontal support, select horizontal_support_only using the observed top and source operation. An active edge, change of level, enclosure or moving support requires its geometry.'
        if not candidates[handle]['sensor_consistent']:return False,'Depth or edge observations contradict this candidate; revise geometry using evidence, not thresholds.'
        if not any(row.get('scene_handle')==handle for row in images):return False,'Inspect the generated scene overlay before choosing it.'
        return True,'Finite estimated scene selected; physical trajectory construction and execution remain required.'

    result=run(stage='reference.scene',context=context,tools=tools,output_schema=contract,
        instructions=('Construct a finite static support hypothesis for the demonstration. Begin by inspecting source RGB/Depth frames needed to see the support and its edges. '
            'Choose measured face regions in normalized original RGB coordinates; use frames revealing the static support rather than hands, moving objects or their shadows. '
            'Use a registered measured plane for a single flat stationary support when the operation needs only its surface. Check its height, gravity registration and actual supported object position. Give separate geometry to an operative edge, step, opening or movable part. For these complex supports reconstruct solid objects with RGB-supported hidden completion. Use measured faces followed by complete_support for general convex parts, or fit_static_cuboid when that simpler family fits the observations. '
            'Missing boundaries are inferred hypotheses, never observed dimensions. Do not force surfaces horizontal or fit depth points from another background object to a support. Separate components preserve holes and gaps. '
            'All geometry providers share three candidate calls. Leave a call for completing measured faces. Each constructed scene is checked over all source Depth frames. Inspect its overlay on the next round. '
            'On conflict, use the actual evidence to revise regions or shape hypotheses within the candidate budget. Do not change source, gravity, threshold, physics, time or evaluator. '
            'If geometry is unsupported by this tool family, state the concrete missing capability, never fake a successful result. '
            'No GT motion, object trajectories or task outcome is available. Full physical reference construction follows this substage. '
            'After requesting images or fitting a new candidate return working, so the next round sees the evidence. Return ready only with an actual sensor-consistent scene handle.'),
        output=output/'session',accept=accept,image_records=records,image_paths=paths,
        max_rounds=max_rounds,program_wall_s=600,resume=resume,resume_source_package=resume_source_package)
    if result['status']=='stage_complete':
        folder=output/'candidates'/result['value']['scene_handle']
        if result['value'].get('support_scope')=='horizontal_support_only' and json.loads((folder/'SCENE.json').read_bytes()).get('geometry_family')=='measured_planar_patches':
            write(folder/'PLANAR_SUPPORT_USE.json',dict(scope='horizontal_support_only',source_sha256=digest(manifest),
                  scene_sha256=digest(folder/'SCENE.json'),session=str((output/'session/SESSION.json').resolve()),
                  session_sha256=digest(output/'session/SESSION.json'),collision_thickness='Numerical contact skin'))
        write(output/'SELECTED_SCENE.json',dict(scene=str(folder/'SCENE.json'),scene_sha256=digest(folder/'SCENE.json'),
            depth_check_sha256=digest(folder/'DEPTH_CHECK.json'),session_sha256=digest(output/'session/SESSION.json'),
            physical_reference_complete=False))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for name in ('manifest','gravity','observation','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--resume-source-package',type=Path)
    args=parser.parse_args();result=reconstruct(**vars(args))
    print(json.dumps(dict(status=result['status'],physical_reference_complete=False),indent=2))
