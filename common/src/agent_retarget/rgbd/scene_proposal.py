"""Bind an independently checked finite measured-scene proposal.

Sensor consistency is an input check, not physical or task-success admission.
The existing complete-reference / initialization / execution gates still apply.
"""
from pathlib import Path
import json
from .visual_evidence import digest
from .rgbd_contract import InputError


def validate(path, manifest=None):
    path=Path(path);scene=json.loads(path.read_text())
    if scene.get('schema')!='dex-measured-boundaries-v2':raise InputError('Unsupported external scene authority')
    if scene.get('state')!='proposed' or not scene.get('supports'):raise InputError('Scene proposal is unresolved')
    for key in ('object_trajectory_used','ground_truth_loaded','simulation_result_used'):
        if scene.get(key) is not False:raise InputError('Measured boundary proposal used forbidden inputs: '+key)
    for name,expected in scene['input_sha256'].items():
        if digest(name)!=expected:raise InputError('Scene evidence changed: '+name)
    if manifest is not None and scene['input_sha256'].get(str(Path(manifest).resolve()))!=digest(manifest):
        raise InputError('Scene proposal belongs to another source')
    gravity=[]
    for name in scene['input_sha256']:
        candidate=json.loads(Path(name).read_text())
        if candidate.get('schema') in ('dex-visual-gravity-v1','dex-calibrated-frame-gravity-v1'):gravity.append((name,candidate))
    if len(gravity)!=1:raise InputError('One independent up-direction authority is required')
    source_paths=[Path(n) for n in scene['input_sha256'] if json.loads(Path(n).read_text()).get('schema_version')=='dex-rgbd-input-v1']
    if len(source_paths)!=1:raise InputError('Exact sensor source is required')
    from .gravity_evidence import load as load_gravity
    gravity=[load_gravity(gravity[0][0],source_paths[0])]
    from .rgbd_contract import load_manifest
    sensor=load_manifest(source_paths[0])
    factors=[json.loads(Path(n).read_text()) for n in scene['input_sha256'] if Path(n).name=='SUPPORT_FACTORS.json']
    if len(factors)!=1:raise InputError('Measured factor evidence required')
    factors=factors[0]
    audit_path=path.parent/'FULL_DEPTH_AUDIT.json'
    if not audit_path.is_file():raise InputError('Full-source independent Depth check required')
    audit=json.loads(audit_path.read_text())
    if audit.get('scene_sha256')!=digest(path) or audit.get('source_frames')!=scene['source_frames']:
        raise InputError('Independent Depth check is stale or incomplete')
    if audit.get('manifest_sha256')!=gravity[0]['source_manifest_sha256']:
        raise InputError('Gravity and depth checks use different source inputs')
    leaves=audit.get('source_frame_inputs',[])
    if len(leaves)!=scene['source_frames']:raise InputError('Full RGB/Depth leaf hashes are required')
    for i,(leaf,frame) in enumerate(zip(leaves,sensor['frames'])):
        if (leaf['frame_index']!=i or leaf['source_time_s']!=frame['source_time_s'] or
            leaf['rgb_sha256']!=digest(source_paths[0].parent/frame['rgb']) or
            leaf['depth_sha256']!=digest(source_paths[0].parent/frame['depth'])):
            raise InputError('A sensor frame changed after scene verification')
    for component in scene['supports']:
        if component.get('scene_role')!='observed_static_boundary' or component.get('hidden_completion_used') is not False:
            raise InputError('Unmeasured load-bearing completion cannot masquerade as a visible boundary')
        row=next((r for r in audit['rows'] if r['support_id']==component['component_id']),None)
        factor=next((r for r in factors['rows'] if r['support_id']==component['component_id']),None)
        if row is None or factor is None or row['checked_frames']!=scene['source_frames'] or row['total_rays']<=0:
            raise InputError('Missing complete scene sensor audit')
        # Sensor outlier allowance is measured from the frozen visible-plane
        # fit. It is not an execution success threshold or fitted score.
        allowance=1-factor['front_plane']['inlier_fraction']
        if (row['p95_positive_free_space_conflict_m']>scene['settings']['plane_distance_m'] or
                row['conflicting_rays']/row['total_rays']>allowance):
            raise InputError('Scene contradicts measured free space beyond the observed depth outlier rate')
    return scene


def bind(path, manifest, output):
    path,output=map(Path,[path,output]);scene=validate(path,manifest)
    if output.exists():raise FileExistsError('Use a new immutable preparation revision')
    output.mkdir(parents=True)
    for name in ['OBSERVED_SCENE.json','FULL_DEPTH_AUDIT.json']:
        (output/name).write_bytes((path.parent/name).read_bytes())
    validate(output/'OBSERVED_SCENE.json',manifest)
    return scene
