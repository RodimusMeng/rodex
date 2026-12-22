"""Authenticate the promoted rigid asset and recheck unaffected bodies before reopening scene review."""
import json
from pathlib import Path
from agent_retarget.common import verified_digest
from agent_retarget.scene_init.background import verify_preserved_members

def load(path):
    return json.loads(Path(path).read_bytes())

def validate_revision(repair,root,original_plan,new_desc,parent_topology,candidate_topology,pinned):
    import mujoco
    uid=repair['object_id']
    expected=dict(candidate_topology)
    added=expected.pop(uid,None)
    if (uid in parent_topology or expected!=parent_topology or not added
            or added.get('component_ids')!=[uid] or added.get('root_component_id')!=uid):
        raise ValueError('Reviewed revision must add exactly the named source object as a native asset')
    stage=root/'stages'
    order=load(pinned(repair['order'],stage/'reference'))
    result=load(pinned(repair['author_result'],stage/'reference'))
    finding=order['independent_scene_finding']
    scene=Path(new_desc['scene']); assets=load(scene/'ASSETS.json')
    asset=assets[uid];proof=asset['asset_provenance']
    native_ref={k:proof['native'][k] for k in ('path','sha256')}
    if repair.get('author_frame_registration'):
        native=pinned(native_ref,scene.parent)
        validate_author_frame(repair,native,proof,result,scene,pinned,stage)
    else:
        native=pinned(native_ref,stage/'reference')
    source_mesh=Path(new_desc['meshes'][uid])
    source_urdf=Path(result['compiled_urdf'])
    if (order['parts']!=[uid] or order['asset_group']!=uid or finding['object_id']!=uid
            or finding['raw']!=original_plan['prelude_raw_origin'] or proof['order']!=repair['order']
            or not (order['source_card']==finding['source_card']==proof['source_card']==original_plan['source_task_card'])
            or result['source_gt_unchanged'] is not True or result['source_object_id']!=uid
            or result['source_mesh_sha256']!=verified_digest(source_mesh)
            or result['original_rgb_sha256']!=finding['image']['sha256']
            or verified_digest(pinned(finding['image'],stage/'reference'))!=result['original_rgb_sha256']
            or result['compiled_sha256'][str(source_urdf)]!=verified_digest(source_urdf)
            or proof['native']['input_sha256'].get(str(source_urdf))!=result['compiled_sha256'][str(source_urdf)]
            or asset['source_model_sha256']!=verified_digest(native)):
        raise ValueError('Reviewed asset must bind its source mesh, observed frame, author model, and original task card')
    parent=pinned(finding['parent'],stage/'prelude_raw').parent
    old=load(parent/'BINDINGS.json');new=load(scene/'BINDINGS.json')
    if set(r['object_id'] for r in old)!=set(r['object_id'] for r in new):
        raise ValueError('Reviewed compilation changed scene membership')
    verify_preserved_members(mujoco.MjModel.from_binary_path(str(scene/'model.mjb')),new,
        mujoco.MjModel.from_binary_path(str(parent/'model.mjb')),old,
        [r['object_id'] for r in old if r['object_id']!=uid],old_assets=load(parent/'ASSETS.json'),assets=assets)


def validate_author_frame(repair,native,proof,result,scene,pinned,stage):
    """Bind the compiled author script's stated coordinate map to the actual native bytes."""
    import hashlib
    import numpy as np
    from agent_retarget.scene_init.authored_frame import registered_native_bytes
    source_frame=load(pinned(repair['author_frame_registration'],scene.parent))
    original=pinned(dict(path=source_frame['original_native'],sha256=source_frame['original_native_sha256']),stage/'reference')
    original_hash=verified_digest(original)
    if proof['native']['input_sha256'].get(str(original))!=original_hash:
        raise ValueError('Registration does not bind the original native asset')
    author_result=pinned(repair['author_result'],stage/'reference')
    author_input=load(pinned(repair['author_input'],author_result.parent))
    author=load(pinned(repair['author_launch'],author_result.parent))
    record=Path(result['compile_record']).resolve(strict=True)
    program=Path(author['model_path']).resolve(strict=True)
    if not program.is_relative_to(record) or verified_digest(program)!=source_frame['author_model_sha256']:
        raise ValueError('Source frame registration does not bind the compiled author program')
    if (author_input['released_mesh_sha256']!=result['source_mesh_sha256']
            or author_input['object_id']!=repair['object_id']
            or repair['author_input']['sha256']!=source_frame['author_input_sha256']):
        raise ValueError('Source frame declaration belongs to another input')
    # Only the documented convention has an independently measured compiled pair.
    # A different author convention needs its own registration evidence.
    matrix=np.array([[-1.,0,0],[0,0,1],[0,1,0]])
    if (author_input['up_axis']!='+Y' or author_input['front_axis']!='-Z'
            or '(-x, z, y), no translation' not in program.read_text()
            or not np.array_equal(source_frame['source_from_authored'],matrix)
            or hashlib.sha256(registered_native_bytes(original,matrix)).hexdigest()!=verified_digest(native)):
        raise ValueError('Registered asset does not reproduce the declared inverse author frame')
