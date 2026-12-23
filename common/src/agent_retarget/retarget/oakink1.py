"""Read original OakInk-Image annotations without a second scene/solver pipeline.

The official loader's sequence/actor/camera indexing and transforms are used:
general_info contains world-space MANO and T_w_o, while hand_j/hand_v and
obj_transf are camera-space. The returned source package is unexecuted input
to existing scene_init tools, not an AnnotatedPreparedSource or a physical
admission. Source completeness means the complete released annotated span.
"""
from agent_retarget.storage_pressure import atomic_npz
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import re
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import dump


OFFICIAL_SHA256 = 'dc64402d65cff3c1e2dd40fb560fcc81e3757e1936f44d353c381874489d71ea'
FPS = 30.
CAMERAS = ('north_east_color', 'south_east_color', 'north_west_color', 'south_west_color')
INTENTS = {'0001': 'use', '0002': 'hold', '0003': 'liftup', '0004': 'handover'}
TIMING_SOURCE = 'https://github.com/oakink/OakInk/issues/11#issuecomment-2367429209'
WORLD_SOURCE = 'https://github.com/oakink/OakInk/issues/15#issuecomment-2746144433'
LOADER_SOURCE = 'https://github.com/oakink/OakInk/blob/main/oikit/oi_image/oi_image.py'
ASSET_SOURCE = 'https://github.com/oakink/OakInk/blob/main/oikit/oi_image/utils.py'


def _sha(path):
    # Unlike the small-artifact helper, never read the 3.7GB ZIP into memory.
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _array(value, shape, label):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    result = np.array(value, copy=True)
    if result.shape != shape or result.dtype.kind not in 'fi' or not np.isfinite(result).all():
        raise ValueError('Invalid original annotation: ' + label)
    return result


def _rigid(value, label):
    result = _array(value, (4, 4), label)
    from agent_retarget.scene_init.source import source_rigid_transforms_valid
    if not source_rigid_transforms_valid(result):
        raise ValueError('Nonrigid original transform: ' + label)
    return result


def _mano_array(value, shape, label):
    """Official hand_pose uses reshape(16,4); preserve its values and raw shape."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    raw = np.asarray(value)
    if raw.size != int(np.prod(shape)):
        raise ValueError('Invalid original MANO field size: ' + label)
    return _array(raw.reshape(shape), shape, label), list(raw.shape)


def _points_to_world(points, world_from_camera):
    return points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


class OakInkImageArchive:
    """One read-only verified ZIP handle, reusable across a whole source cohort.

    Pickle is read only after matching the fixed official whole-archive SHA.
    No configurable checksum bypass, extraction, scene alteration or outcome
    filtering is provided. Every actually read ZIP member also checks its CRC.
    """
    def __init__(self, dataset_root):
        self.root = Path(dataset_root).resolve()
        self.archive_path = self.root / 'zipped/image/anno_v2.1.zip'
        self.index_path = self.root / 'image/anno/seq_all.json'
        self.status_path = self.root / 'image/anno/seq_status.json'
        self.metadata_path = self.root / 'shape/metaV2/object_id.json'
        actual = _sha(self.archive_path)
        if actual != OFFICIAL_SHA256:
            raise ValueError('Original OakInk-1 annotation ZIP does not match the official release SHA256')
        self.archive = zipfile.ZipFile(self.archive_path)
        self.original = {str(p): _sha(p) for p in
                         (self.index_path, self.status_path, self.metadata_path)}
        self.original[str(self.archive_path)] = actual
        self.stats = {p: self._stat(Path(p)) for p in self.original}
        self.metadata = json.loads(self.metadata_path.read_text())
        self.status = json.loads(self.status_path.read_text())
        self.index = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        seen = set()
        for row in json.loads(self.index_path.read_text()):
            if (not isinstance(row, list) or len(row) != 4 or row[0] not in self.status
                    or any(type(v) is not int for v in row[1:])
                    or row[1] not in (0, 1) or row[2] < 0 or row[3] not in range(4)):
                self.close()
                raise ValueError('Malformed original OakInk sequence index')
            identity = tuple(row)
            if identity in seen:
                self.close()
                raise ValueError('Duplicated original annotation index')
            seen.add(identity)
            self.index[row[0]][row[1]][row[2]].add(row[3])
        # Disk JSON indexes must actually be the corresponding original members.
        for path in (self.index_path, self.status_path):
            member = 'anno/' + path.name
            content = self.archive.read(member)
            if hashlib.sha256(content).hexdigest() != self.original[str(path)]:
                self.close()
                raise ValueError('Extracted original index differs from the official ZIP: ' + member)

    @staticmethod
    def _stat(path):
        value = path.stat()
        return value.st_size, value.st_mtime_ns, value.st_ino

    def check(self):
        if any(self._stat(Path(p)) != stat for p, stat in self.stats.items()):
            raise ValueError('Read-only original dataset changed during export')

    def close(self):
        if hasattr(self, 'archive'):
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def inspect_sequence(self, source_id):
        if (not re.fullmatch(r'[A-Z][0-9]{5}_[0-9]{4}_[0-9]{4}(?:_[0-9]{4})?/\d{4}(?:-\d{2}){5}', source_id)
                or source_id not in self.index):
            raise ValueError('Unknown original OakInk-Image sequence')
        fields = source_id.split('/')[0].split('_')
        intent = INTENTS[fields[1]]
        actors = self.index[source_id]
        return dict(dataset='OakInk1-Image-v2.1', source_id=source_id,
                    object_id=fields[0], intent=intent, status=self.status[source_id],
                    actors=[dict(actor_flag=a, subject_id=fields[2 + a], hand_side='right',
                                 source_frame_ids=sorted(frames)) for a, frames in sorted(actors.items())],
                    actor_mapping='Separate people, each with a right hand; never relabeled as one bimanual person',
                    complete_scope='Entire original released annotated span, not unannotated RGB outside it')

    def _read(self, member, members):
        value = self.archive.read(member)  # zipfile verifies CRC, including local header.
        info = self.archive.getinfo(member)
        members[member] = dict(sha256=hashlib.sha256(value).hexdigest(),
            crc32=f'{info.CRC:08x}', bytes=info.file_size,
            compressed_bytes=info.compress_size, local_header_offset=info.header_offset)
        return pickle.loads(value)

    def export(self, source_id, output, *, camera_id=0, split='unassigned'):
        """Publish only original metric source arrays for existing scene/IK tools.

        No physics is run; no collision/support geometry or contacts are
        invented. A two-person handover requires a declared actor-to-robot
        policy and is deliberately not silently converted into two hands.
        """
        self.check()
        identity = self.inspect_sequence(source_id)
        if identity['intent'] == 'handover' or len(identity['actors']) != 1 or identity['actors'][0]['actor_flag'] != 0:
            raise ValueError('Two-person OakInk handover requires an explicit multi-actor adapter; not one bimanual person')
        if type(camera_id) is not int or camera_id not in range(4):
            raise ValueError('A real original camera ID 0..3 is required')
        if not isinstance(split, str) or not split.strip():
            raise ValueError('Host campaign split or explicit unassigned split required')
        oid = identity['object_id']
        mesh = self.root / 'image/obj' / (oid + '.obj')
        metadata = self.metadata.get(oid)
        if not mesh.is_file() or not metadata:
            raise ValueError('Original image/obj asset and official object metadata required')
        # Exactly the official image loader's asset frame, not COM-centering:
        # obj_anno transforms bbox-centered image/obj vertices. Shape metadata
        # may omit scale; the image loader does not rescale these assets.
        import trimesh
        canonical = trimesh.load(mesh, process=False, skip_materials=True, force='mesh')
        if (not len(canonical.vertices) or not len(canonical.faces)
                or not np.isfinite(canonical.vertices).all()):
            raise ValueError('Invalid original image object surface')
        bbox_center = (canonical.vertices.min(0) + canonical.vertices.max(0)) / 2
        canonical.vertices = canonical.vertices - bbox_center
        frames = np.asarray(identity['actors'][0]['source_frame_ids'], dtype=np.int64)
        if len(frames) < 2:
            raise ValueError('Complete annotated sequence needs at least two original frames')
        times = (frames - frames[0]).astype(np.float64) / FPS
        duration = float(times[-1])
        members, rows, media = {}, [], []
        for frame in frames:
            available = self.index[source_id][0][int(frame)]
            camera = camera_id if camera_id in available else min(available)
            key = '__'.join(map(str, (source_id, 0, int(frame), camera))).replace('/', '__')
            raw = {kind: self._read(f'anno/{kind}/{key}.pkl', members)
                   for kind in ('general_info', 'hand_j', 'hand_v', 'obj_transf', 'cam_intr')}
            general = raw['general_info']
            camera_from_world = _rigid(general['cam_extr'], 'T_c_w')
            world_from_camera = np.linalg.inv(camera_from_world.astype(np.float64))
            object_world = _rigid(general['obj_anno'], 'T_w_o')
            object_camera = _rigid(raw['obj_transf'], 'T_c_o')
            if not np.allclose(camera_from_world @ object_world, object_camera, atol=1e-5, rtol=0):
                raise ValueError('Original object world/camera transforms disagree')
            K = _array(general['cam_intr'], (3, 3), 'camera intrinsics')
            if not np.array_equal(K, _array(raw['cam_intr'], (3, 3), 'camera intrinsics copy')):
                raise ValueError('Original camera intrinsic records disagree')
            joints = _array(raw['hand_j'], (21, 3), 'camera-space joints')
            vertices = _array(raw['hand_v'], (778, 3), 'camera-space vertices')
            hand = general['hand_anno']
            pose, pose_shape = _mano_array(hand['hand_pose'], (16, 4), 'original MANO quaternions')
            betas, betas_shape = _mano_array(hand['hand_shape'], (10,), 'MANO shape')
            translation, translation_shape = _mano_array(hand['hand_tsl'], (3,), 'MANO model translation')
            # The official quaternion-to-matrix path handles nonunit scales.
            # Preserve the original numbers; do not reject/retune a tolerance
            # around serialization roundoff or overwrite GT with normalized q.
            if np.any(np.linalg.norm(pose, axis=-1) == 0):
                raise ValueError('Original MANO contains a zero quaternion')
            # Official get_mano_pose maps raw world root as R_c_w @ R_wrist.
            # Geometry is camera-space, but raw general_info.hand_pose is not.
            rotation = Rotation.from_quat(pose[0, [1, 2, 3, 0]]).as_matrix()
            rows.append(dict(camera=camera, K=K, T_c_w=camera_from_world,
                T_w_c=world_from_camera, object_world=object_world, object_camera=object_camera,
                joints_camera=joints, vertices_camera=vertices,
                joints_world=_points_to_world(joints, world_from_camera),
                vertices_world=_points_to_world(vertices, world_from_camera),
                pose=pose, betas=betas, tsl=translation, rotation=rotation,
                original_mano_shapes=dict(hand_pose=pose_shape, hand_shape=betas_shape,
                                          hand_tsl=translation_shape)))
            path = self.root / 'image/stream_release_v2' / source_id / f'{CAMERAS[camera]}_{frame}.png'
            media.append(dict(source_frame_id=int(frame), source_s=float(times[len(rows) - 1]),
                camera_id=camera, image_path=str(path), available=path.is_file(),
                archive_member='stream_release_v2/' + source_id + '/' + path.name))
        stack = lambda key: np.stack([r[key] for r in rows])
        motion = dict(frame_ids=frames, source_time_s=times, source_nominal_fps=np.asarray(FPS),
            source_capture_offset_s=np.asarray(float(frames[0] / FPS)), world_from_source=np.eye(4),
            object_ids=np.asarray([oid]), object_transforms=stack('object_world')[:, None],
            rh__pose_coeffs=stack('pose'), rh__betas=stack('betas'), rh__tsl=stack('tsl'),
            right_wrist_positions=stack('joints_world')[:, 0], right_wrist_rotations=stack('rotation'))
        geometry = dict(right_joints=stack('joints_world'), right_vertices=stack('vertices_world'),
            left_joints=np.full((len(frames), 21, 3), np.nan),
            left_vertices=np.full((len(frames), 778, 3), np.nan))
        camera = dict(frame_ids=frames, source_time_s=times, camera_ids=stack('camera'),
            intrinsics=stack('K'), world_to_camera=stack('T_c_w'), camera_to_world=stack('T_w_c'),
            object_transforms_camera=stack('object_camera'),
            right_joints_camera=stack('joints_camera'), right_vertices_camera=stack('vertices_camera'))
        name = metadata['name']
        key = identity['intent'] + '_' + name + '__' + hashlib.sha256(source_id.encode()).hexdigest()[:12]
        provenance = 'Official OakInk-Image sequence intent and original right-hand participant; full annotated span. No per-frame contact or functional-success annotation inferred.'
        stage = dict(segment_id=key + '#original_intent', source_start_s=0., source_end_s=duration,
            role_intervals_source_s=dict(left=None, right=[0., duration]),
            annotation=dict(primitive=identity['intent'], primitive_rh=identity['intent'],
                primitive_lh=None, interaction_mode='right_only', obj_list=[oid],
                obj_list_rh=[oid], obj_list_lh=[]),
            description=dict(seg_desc=identity['intent'] + ' ' + name,
                interval_meaning='Original sequence participation, not measured force/contact interval'),
            label_provenance=provenance, official_semantics=True)
        context = dict(dataset=identity['dataset'], source_id=source_id, source_sequence=source_id,
            key=key, split=split, active_hands=['right'], official_semantics=True,
            task_target=identity['intent'] + ' ' + name, label_provenance=provenance,
            objects={oid: dict(instance_root_id=oid, original_metadata=metadata)}, stages=[stage],
            asset_coordinates=dict(source=ASSET_SOURCE,
                transform='canonical_vertices = original_vertices - bbox_center; T_w_o unchanged',
                bbox_center_original_m=bbox_center.tolist(), scale_factor=1.,
                units='Original image/obj metric coordinates; official loader applies no scaling'),
            scope=dict(kind='complete_parent', start_s=0., end_s=duration, parent_duration_s=duration,
                segment_ids=[stage['segment_id']], through_segment=None, whole_parent=True,
                all_objects_preserved=True, source_reset_count=0, official_semantics=True),
            scope_definition=identity['complete_scope'], original_sequence=identity,
            source_nominal_fps=FPS, timing_source=TIMING_SOURCE,
            world_frame=dict(world_from_source=np.eye(4).tolist(), origin_source=WORLD_SOURCE,
                up='Z-up calibration/table engineering prior, supported by original camera transforms',
                measured_gravity_available=False, source_units='meter'),
            original_mano=dict(quaternion_order='wxyz', pose_frame='world root; local articulated joints',
                original_shapes=[row['original_mano_shapes'] for row in rows],
                serialization='Official value-preserving reshape; exact raw values/shape remain in bound ZIP members',
                translation='Original model translation; not substituted for joint-0 wrist',
                geometry_transform='Inverse original T_c_w applied to camera-space joints/vertices',
                root_transform='Raw world root, matching official R_c_w @ R_root camera conversion'),
            source_media=dict(complete=all(x['available'] for x in media), frames=media,
                depth_available=False, missing_is_not_a_fabricated_observation=True),
            support_geometry=dict(available=False, original_support_mesh_supplied=False,
                interpretation='Existing scene_init must declare any inferred support geometry separately'),
            functional_success_predicate_supplied=False, source_loader=LOADER_SOURCE)
        output = Path(output).resolve()
        if output.is_relative_to(self.root):
            raise ValueError('Export cannot write into the read-only original dataset root')
        output.mkdir(parents=True, exist_ok=False)
        assets = output / 'assets'
        assets.mkdir()
        canonical_mesh = assets / (oid + '.obj')
        canonical.export(canonical_mesh)
        canonical_from_original = np.eye(4)
        canonical_from_original[:3, 3] = -bbox_center
        asset_record = dict(original_path=str(mesh), original_sha256=_sha(mesh),
            canonical_path=str(canonical_mesh), canonical_sha256=_sha(canonical_mesh),
            canonical_from_original=canonical_from_original.tolist(),
            method='Official OakInk image loader bbox-center subtraction, not center of mass',
            units_to_m=1., topology_modified=False, object_world_poses_modified=False,
            official_source=ASSET_SOURCE)
        dump(output / 'ASSET_FRAME.json', {oid: asset_record})
        for filename, arrays in (('motion.npz', motion), ('geometry.npz', geometry), ('camera.npz', camera)):
            atomic_npz(np.savez_compressed, output / filename, **arrays)
        dump(output / 'context.json', context)
        dump(output / 'SOURCE_MEMBERS.json', dict(archive=str(self.archive_path),
            archive_sha256=OFFICIAL_SHA256, source_id=source_id, members=members))
        self.check()
        inputs = dict(self.original, **{str(mesh): _sha(mesh)})
        outputs = {str(p): _sha(p) for p in output.rglob('*') if p.is_file()}
        package = dict(schema='dex-oakink1-source-package-v1', dataset=identity['dataset'],
            source_id=source_id, key=key, motion=str(output / 'motion.npz'),
            geometry=str(output / 'geometry.npz'), context=str(output / 'context.json'),
            camera=str(output / 'camera.npz'), source_members=str(output / 'SOURCE_MEMBERS.json'),
            meshes={oid: str(canonical_mesh)}, source_assets={oid: asset_record}, active_hands=['right'],
            original_inputs={'annotation.zip': str(self.archive_path),
                'seq_all.json': str(self.index_path), 'seq_status.json': str(self.status_path),
                'object_id.json': str(self.metadata_path), 'object.obj': str(mesh)},
            input_sha256=inputs, output_sha256=outputs,
            official_archive_sha256_verified=True, source_complete=True,
            source_converter=str(Path(__file__).resolve()), source_converter_sha256=_sha(__file__),
            source_complete_scope='Entire original released annotated span for this actor, not raw RGB outside it',
            original_mano_preserved=True, wrist_is_original_joint_zero=True,
            physical_execution_verified=False, scene_prepared=False, final_task_success=None,
            downstream='Existing scene_init.prepare_scene and hand_targets/IK, then AnnotatedPreparedSource')
        dump(output / 'SOURCE_PACKAGE.json', package)
        return output / 'SOURCE_PACKAGE.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--source-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera-id', type=int, default=0)
    parser.add_argument('--split', default='unassigned')
    args = parser.parse_args()
    with OakInkImageArchive(args.dataset_root) as source:
        print(source.export(args.source_id, args.output, camera_id=args.camera_id, split=args.split))




def observation_index(package_path, output=None, *, image_store=None, rgb_verification=None):
    """Index every actually released camera without replacing primary RGB.

    The optional store is explicit pinned archive metadata plus a writable
    cache, never an inferred camera or a search through unrelated directories.
    """
    from agent_retarget.common import digest
    package_path=Path(package_path).resolve();package=json.loads(package_path.read_text())
    if package.get('schema')!='dex-oakink1-source-package-v1' or not package.get('official_archive_sha256_verified'):
        raise ValueError('A verified original source package is required')
    with np.load(package['motion'],allow_pickle=False) as z:
        frames=z['frame_ids'].copy();clock=z['source_time_s'].copy();world=z['world_from_source'].copy()
    original=package['original_inputs'];index=Path(original['seq_all.json'])
    if digest(index)!=package['input_sha256'][str(index)]:raise ValueError('Original camera/frame index changed')
    known={int(f):[] for f in frames}
    for sid,actor,frame,camera in json.loads(index.read_text()):
        if sid==package['source_id'] and actor==0 and frame in known:
            if camera not in range(len(CAMERAS)):raise ValueError('Unknown release camera')
            known[frame].append(camera)
    root=Path(original['object.obj']).parents[2]
    fixed={str(package_path):digest(package_path),str(index):digest(index),str(Path(package['motion'])):digest(package['motion'])}
    if package.get('source_members'):fixed[str(Path(package['source_members']))]=digest(package['source_members'])
    store=None
    if image_store is not None:
        if set(image_store)!={'identity','central_directory','cache'}:raise ValueError('Explicit pinned identity, central directory and cache required')
        store={k:str(Path(v).resolve()) for k,v in image_store.items()}
        for key in ('identity','central_directory'):fixed[store[key]]=digest(store[key])
        identity=json.loads(Path(store['identity']).read_text())
        if fixed[store['central_directory']]!=identity['central_directory']['sha256']:raise ValueError('Original image central directory changed')
        if not re.fullmatch('[0-9a-f]{40}',identity['revision']):raise ValueError('Pinned release revision required')
        if Path(store['cache']).is_relative_to(root):raise ValueError('Original dataset remains read-only')
    verified={}
    if rgb_verification is not None:
        verification=json.loads(Path(rgb_verification).read_text());fixed[str(Path(rgb_verification).resolve())]=digest(rgb_verification)
        if verification.get('schema')=='dex-original-dataset-observations-v1':
            if verification.get('original_rgb') is not True or verification.get('source_id')!=package['source_id']:raise ValueError('Primary original observation provenance differs from source')
            verified={r['archive_member']:r['rgb_sha256'] for r in verification['image_evidence']}
        else:
            if verification.get('complete') is not True or verification.get('errors'):raise ValueError('Original image verification must be complete')
            verified={r['member']:r['sha256'] for r in verification['records']}
    rows=[]
    for i,(frame,t) in enumerate(zip(frames,clock)):
        cameras=sorted(set(known[int(frame)]))
        if not cameras:raise ValueError('Original source frame has no released camera')
        rows.append(dict(frame_index=i,source_frame_id=int(frame),source_time_s=float(t),cameras=[dict(camera_id=c,
            view_id='camera_'+str(c),camera_name=CAMERAS[c],archive_member=f'stream_release_v2/{package["source_id"]}/{CAMERAS[c]}_{int(frame)}.png',
            local_image=str(root/'image/stream_release_v2'/package['source_id']/f'{CAMERAS[c]}_{int(frame)}.png'),
            cache_status='present_unverified' if (root/'image/stream_release_v2'/package['source_id']/f'{CAMERAS[c]}_{int(frame)}.png').is_file() else 'not_cached',
            verified_image_sha256=verified.get(f'stream_release_v2/{package["source_id"]}/{CAMERAS[c]}_{int(frame)}.png'),
            calibration_status='released_original_annotation') for c in cameras]))
    value=dict(schema='dex-oakink1-observation-index-v1',source_id=package['source_id'],dataset=package['dataset'],
        package=str(package_path),dataset_root=str(root),annotation_archive=original['annotation.zip'],
        annotation_archive_sha256=package['input_sha256'][original['annotation.zip']],frames=rows,world_from_source=world.tolist(),
        image_store=store,rgb_verification=str(Path(rgb_verification).resolve()) if rgb_verification is not None else None,source_clock_unchanged=True,depth_available=False,
        availability_policy='not_cached is not absent from release; fetch only requested original camera/frame, never synthesize another view',input_sha256=fixed)
    if output is None:return value
    dump(output,value);return Path(output)


def _image_directory(path,count):
    """Reuse stdlib decoding of the existing split ZIP64 central directory."""
    import io,struct
    data=Path(path).read_bytes()
    end64=struct.pack(zipfile.structEndArchive64,zipfile.stringEndArchive64,44,45,45,0,0,count,count,len(data),0)
    locator=struct.pack(zipfile.structEndArchive64Locator,zipfile.stringEndArchive64Locator,0,len(data),1)
    end=struct.pack(zipfile.structEndArchive,zipfile.stringEndArchive,0,0,65535,65535,len(data),0,0)
    with zipfile.ZipFile(io.BytesIO(data+end64+locator+end)) as archive:rows=archive.infolist()
    if len(rows)!=count:raise ValueError('Original central entry count changed')
    return {r.filename:r for r in rows}


def _fetch_png(info,identity,*,timeout_s=30,requests=None):
    """One bounded original range read, ZIP local-header/CRC verified; no retry."""
    import copy,io,struct,urllib.request,zlib
    if info.flag_bits&1:raise ValueError('Encrypted original image members are unsupported')
    parts=identity['parts'];revision=identity['revision'];disk=info.volume;offset=info.header_offset
    size=info.compress_size+512;chunks=[];requests=[] if requests is None else requests
    while size:
        part=parts[disk];take=min(size,part['size']-offset)
        if take<=0 or not re.fullmatch(r'image/stream_zipped/oakink_image_v2\.(?:z\d\d|zip)',part['path']):raise ValueError('Invalid pinned image archive part')
        url=f'https://huggingface.co/datasets/oakink/OakInk-v1/resolve/{revision}/{part["path"]}?download=true'
        expected=f'bytes {offset}-{offset+take-1}/{part["size"]}'
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{offset+take-1}','Accept-Encoding':'identity'})
        receipt=dict(url=url,range=expected,status='dispatched',response_sha256=None);requests.append(receipt)
        with urllib.request.urlopen(request,timeout=timeout_s) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=expected:raise ValueError('Origin did not return the exact original byte range')
            data=response.read(take+1)
        if len(data)!=take:raise ValueError('Original range size mismatch')
        chunks.append(data);receipt.update(status='complete',response_sha256=hashlib.sha256(data).hexdigest())
        size-=take;disk+=1;offset=0
    blob=b''.join(chunks)
    if blob[:4]!=zipfile.stringFileHeader:raise ValueError('Missing original local ZIP header')
    header=struct.unpack_from(zipfile.structFileHeader,blob)
    used=30+header[zipfile._FH_FILENAME_LENGTH]+header[zipfile._FH_EXTRA_FIELD_LENGTH]+info.compress_size
    if used>len(blob):raise ValueError('Original local ZIP header exceeds bounded read')
    blob=blob[:used];end=struct.pack(zipfile.structEndArchive,zipfile.stringEndArchive,0,0,0,0,0,len(blob),0)
    entry=copy.copy(info);entry.header_offset=0;entry._end_offset=len(blob)
    with zipfile.ZipFile(io.BytesIO(blob+end)) as archive:data=archive.read(entry)
    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC or not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Original PNG member size/CRC/type mismatch')
    return data,requests


def read_calibrated_observations(index_path, output, frame_index, *, camera_names=None, fetch_missing=True):
    """Read explicit original cameras/frames on demand; retain missing status."""
    from agent_retarget.common import digest
    from agent_retarget.scene_init.source import world_from_source
    from PIL import Image
    import time,zlib,tempfile,os
    index_path=Path(index_path).resolve();index=json.loads(index_path.read_text())
    if index.get('schema')!='dex-oakink1-observation-index-v1':raise ValueError('Explicit original observation index required')
    for p,h in index['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Bound original observation input changed: '+p)
    if type(frame_index) is not int or not 0<=frame_index<len(index['frames']):raise ValueError('Original frame index outside source')
    row=index['frames'][frame_index];cameras=row['cameras'];available={v['view_id'] for v in cameras}
    if camera_names is not None:
        if not camera_names or len(set(camera_names))!=len(camera_names) or not set(camera_names)<=available:raise ValueError('Requested camera not released at this exact frame')
        cameras=[v for v in cameras if v['view_id'] in camera_names]
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);views=[];states=[];members={};fixed={str(index_path):digest(index_path)}
    store=index.get('image_store');identity=None;directory=None;package=json.loads(Path(index['package']).read_text())
    with np.load(package['motion'],allow_pickle=False) as z:motion={k:z[k] for k in z.files}
    world=world_from_source(motion)
    # Original whole-release verification is inherited from the bound source
    # package. Read only requested ZIP members with CRC+SHA, never rehash or
    # extract the entire annotation archive for each tool observation.
    if (not package.get('official_archive_sha256_verified') or
            package['input_sha256'][package['original_inputs']['annotation.zip']]!=index['annotation_archive_sha256']):
        raise ValueError('Original annotation provenance changed')
    known_members=json.loads(Path(package['source_members']).read_text())['members'] if package.get('source_members') else {}
    def member(archive,name):
        raw=archive.read(name);info=archive.getinfo(name);signature=hashlib.sha256(raw).hexdigest()
        if name in known_members and known_members[name]['sha256']!=signature:raise ValueError('Previously bound original member changed')
        members[name]=dict(sha256=signature,crc32=f'{info.CRC:08x}',bytes=info.file_size,local_header_offset=info.header_offset)
        return pickle.loads(raw)
    with zipfile.ZipFile(index['annotation_archive']) as archive:
        for camera in cameras:
            started=time.monotonic();state=dict(view_id=camera['view_id'],camera_name=camera['camera_name'],archive_member=camera['archive_member'],source_frame_id=row['source_frame_id'],source_time_s=row['source_time_s'],status='not_cached',requests=[],transport_retries=0)
            try:
                key='__'.join(map(str,(index['source_id'],0,row['source_frame_id'],camera['camera_id']))).replace('/','__')
                general=member(archive,'anno/general_info/'+key+'.pkl')
                object_camera=member(archive,'anno/obj_transf/'+key+'.pkl')
                K=_array(general['cam_intr'],(3,3),'original K')
                if not np.array_equal(K,_array(member(archive,'anno/cam_intr/'+key+'.pkl'),(3,3),'original K copy')):raise ValueError('Original intrinsic records disagree')
                e=_rigid(general['cam_extr'],'original camera_from_source')
                original_pose=motion['object_transforms'][frame_index,0]
                if (not np.allclose(general['obj_anno'],original_pose,atol=1e-5,rtol=0) or not np.allclose(e@original_pose,object_camera,atol=1e-5,rtol=0)):
                    raise ValueError('Original camera/object GT binding mismatch')
                state['calibration_status']='verified_original_member_and_source_GT'
                state['annotation_archive_identity_scope']='Reuse original bound source-package whole-archive identity; current requested members CRC/SHA checked, no repeated whole-archive hash'
                image=Path(camera['local_image']);info=None
                if store is not None:
                    if identity is None:
                        identity=json.loads(Path(store['identity']).read_text());directory=_image_directory(store['central_directory'],identity['central_directory']['entries'])
                    info=directory.get(camera['archive_member'])
                    if info is None:raise ValueError('Requested original PNG is absent from pinned image archive')
                    if not image.is_file():image=Path(store['cache'])/camera['archive_member']
                if not image.is_file():
                    if not fetch_missing or store is None:
                        state.update(status='not_cached',fetch_available=store is not None);states.append(state);continue
                    data,_=_fetch_png(info,identity,requests=state['requests']);image.parent.mkdir(parents=True,exist_ok=True)
                    temporary=None
                    try:
                        with tempfile.NamedTemporaryFile(dir=image.parent,prefix=image.name+'.',suffix='.partial',delete=False) as stream:
                            temporary=Path(stream.name);stream.write(data)
                        os.replace(temporary,image);state['downloaded']=True
                    finally:
                        if temporary is not None:temporary.unlink(missing_ok=True)
                data=image.read_bytes()
                if info is None and hashlib.sha256(data).hexdigest()!=camera.get('verified_image_sha256'):
                    raise ValueError('Cached PNG has no matching original transfer receipt or archive CRC')
                if info is not None and (len(data)!=info.file_size or zlib.crc32(data)!=info.CRC):raise ValueError('Cached original PNG differs from pinned archive CRC/size')
                with Image.open(image) as pixels:pixels.load();size=list(pixels.size)
                signature=hashlib.sha256(data).hexdigest();fixed[str(image.resolve())]=signature
                views.append(dict(view_id=camera['view_id'],image=str(image.resolve()),image_sha256=signature,image_size=size,
                    intrinsics=K.tolist(),camera_from_source=e.tolist(),camera_from_world=(e@np.linalg.inv(world)).tolist(),
                    source_frame_id=row['source_frame_id'],source_frame_index=frame_index,source_time_s=row['source_time_s'],original_rgb=True,
                    archive_member=camera['archive_member'],archive_crc32=f'{info.CRC:08x}' if info else None,calibration_members={n:v for n,v in members.items() if key in n}))
                state.update(status='available_verified',image_sha256=signature,crc32=f'{info.CRC:08x}' if info else None)
            except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:state.update(status='read_failed',error_type=type(exc).__name__,error=str(exc))
            finally:state['wall_s']=time.monotonic()-started
            states.append(state);dump(output/'ACQUISITION.json',dict(source_id=index['source_id'],source_frame_index=frame_index,views=states,model_calls=0,primary_timeline_modified=False))
    fixed.update(index['input_sha256'])
    dump(output/'VIEWS.json',dict(schema='dex-calibrated-multiview-source-v1',source_id=index['source_id'],source_dataset=index['dataset'],views=views,
        world_from_source=world.tolist(),available_view_count=len(views),released_view_count=len(row['cameras']),availability=states,
        simultaneous_multiview_available=len(views)>1,depth_available=False,estimated_camera=False,source_clock_unchanged=True,
        coordinate_policy='Original camera_from_source composed exactly once with inverse explicit world_from_source',input_sha256=fixed))
    return output/'VIEWS.json'


if __name__ == '__main__':
    main()
