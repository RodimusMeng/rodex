"""Exact original OakInk2 camera and capture clock for archive-only media."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent_retarget.common import digest
from agent_retarget.scene_init.source import world_from_source


@dataclass
class RegisteredVideoCamera:
    name: str
    rows: tuple
    times: np.ndarray
    intrinsics: np.ndarray
    camera_from_world: np.ndarray
    bindings: dict

    def evidence(self,index,manifest,rgb_size,actual_index,actual_time):
        row=self.rows[index]
        rgb=(manifest.parent/row['rgb']).resolve(strict=True)
        if digest(rgb)!=row['sha256']:
            raise ValueError(f"RGB bytes changed for original source frame {row['source_frame_id']}")
        matrix=self.intrinsics[index]@self.camera_from_world[index,:3]
        return dict(manifest_frame_index=index,source_frame_id=int(row['source_frame_id']),
            source_time_s=float(self.times[index]),camera_id=self.name,decoded_source_rgb_sha256=row['sha256'],
            original_archive_image_sha256=row['original_sha256'],rgb_size_px=list(rgb_size),
            archive_actual_control_index=actual_index,archive_actual_time_s=float(actual_time),
            camera_from_world=self.camera_from_world[index].tolist(),intrinsics=self.intrinsics[index].tolist(),
            source_pixels_from_world=matrix.tolist())

    def render(self,index,renderer,data,camera,source_size,pane_size):
        from .source_pose_view import render_source_grid
        return render_source_grid(renderer,data,camera,np.linalg.inv(self.camera_from_world[index]),
                                  self.intrinsics[index],source_size,pane_size)


def load_registered_camera(manifest, sensors, source):
    if str(source.dataset).casefold()!='oakink2':
        return None
    record=source.record
    extras=record.get('additional_original_inputs',{})
    names={'camera.npz','camera.json'}
    if not names.intersection(extras):
        return None
    if not names<=set(extras):
        raise ValueError('Both original calibration files are required for a registered video')
    manifest=Path(manifest).resolve(strict=True)
    listed=record['input_sha256']
    files=[manifest,*(Path(extras[n]).resolve(strict=True) for n in sorted(names))]
    bindings={str(p):digest(p) for p in files}
    if (Path(record['source_manifest']).resolve()!=manifest or
            str(source.original_source_id)!=sensors['sequence_id'] or
            any(listed.get(p)!=signature for p,signature in bindings.items())):
        raise ValueError('Original video and camera bytes must match the exact frozen source')
    camera_path=Path(extras['camera.npz']).resolve()
    meta_path=Path(extras['camera.json']).resolve()
    clock=manifest.parent/'SOURCE_CLOCK_RECEIPT.json'
    if handoff:=record.get('calibrated_camera_handoff'):
        from .camera_handoff import verify
        descriptor,typed=verify(handoff,source,manifest,extras)
        clock=Path(typed['clock']).resolve(strict=True)
        bindings[str(descriptor)]=handoff['sha256']
    proof=json.loads(clock.read_text())
    bindings[str(clock.resolve())]=digest(clock)
    meta=json.loads(meta_path.read_text())
    rows=proof['frames']
    frames=sensors['frames']
    if (proof['source']!=source.original_source_id or meta['source_sequence']!=source.original_source_id
            or proof['manifest_sha256']!=bindings[str(manifest)] or len(rows)!=len(frames)
            or [v['rgb'] for v in rows]!=[v['rgb'] for v in frames]):
        raise ValueError('Captured RGB list, camera metadata and source clock must identify one sequence')
    with np.load(camera_path,allow_pickle=False) as z:
        names=list(map(str,z['camera_names']))
        frame_ids=z['image_frame_ids']
        times=z['source_time_s']
        intrinsics=z['intrinsics']
        extrinsics=z['extrinsics']
    if (len(names)!=len(set(names)) or names!=meta['cam_selection'] or proof['view'] not in names
            or not np.array_equal(frame_ids,[x['source_frame_id'] for x in rows])
            or not np.array_equal(times,[x['source_time_s'] for x in rows])
            or not np.array_equal(times,[x['source_time_s'] for x in frames])
            or intrinsics.shape!=(len(rows),len(names),3,3) or extrinsics.shape!=(len(rows),len(names),4,4)
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)):
        raise ValueError('Exact captured frame IDs, times and camera names are required')
    index=names.index(proof['view'])
    intrinsics=intrinsics[:,index]
    if not np.array_equal(intrinsics,np.asarray([x['intrinsics'] for x in frames])):
        raise ValueError('Image pinhole intrinsic grid differs from the registered camera')
    poses=extrinsics[:,index]@np.linalg.inv(world_from_source(source.motion))
    rotations=poses[:,:3,:3]
    if (not np.isfinite(poses).all() or not np.allclose(poses[:,3],[0,0,0,1],atol=1e-8)
            or not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-5)
            or not np.allclose(np.linalg.det(rotations),1,atol=1e-5)):
        raise ValueError('Original camera-to-native-world projection is not rigid')
    return RegisteredVideoCamera(proof['view'],tuple(rows),times,intrinsics,poses,bindings)


def _replay_camera_source(candidate):
    """Read only signed calibration prerequisites of a provided replay.

    A frozen source can refer to pre-migration input locations in its builder
    receipt. Use a relocated motion file only when the immutable wrapped
    source lists that file and its bytes match the exact original motion hash.
    """
    from .stage_source import receipt
    path,record=receipt(candidate/'inputs')
    extras=record.get('additional_original_inputs',{})
    name=record.get('provider',{}).get('annotated_preparation')
    if not name or not {'camera.npz','camera.json'}.intersection(extras):
        return None,{}
    preparation=Path(name).resolve(strict=True)
    signed=record['input_sha256']
    prep_sha=digest(preparation)
    if signed.get(str(preparation))!=prep_sha:
        raise ValueError('The archived annotated source description changed')
    frozen=json.loads(preparation.read_text())
    if str(frozen['dataset']).casefold()!='oakink2':
        return None,{}
    original=Path(frozen['motion'])
    expected=frozen['input_sha256'].get(str(original))
    choices=[Path(p) for p,signature in signed.items() if signature==expected and Path(p).name==original.name]
    choices=[p.resolve() for p in choices if p.is_file() and digest(p)==expected]
    if len(set(choices))!=1:
        raise ValueError('One exact signed original motion or byte-identical archived location is required')
    motion_path=choices[0]
    with np.load(motion_path,allow_pickle=False) as value:
        if 'world_from_source' not in value:
            raise ValueError('Recorded motion has no explicit native world registration')
        motion=dict(world_from_source=value['world_from_source'])
    adapter=SimpleNamespace(dataset=frozen['dataset'],original_source_id=frozen['source_id'],record=record,motion=motion)
    return adapter,{str(path.resolve()):digest(path),str(preparation):prep_sha,str(motion_path):expected}


def load_replay_registered_camera(manifest,sensors,candidate):
    source,bindings=_replay_camera_source(candidate)
    if source is None:
        return None
    from agent_retarget.rua.native_dynamics import verify_replay_pair
    execution=candidate/'execution'
    verify_replay_pair(candidate/'prepared',execution)
    camera=load_registered_camera(manifest,sensors,source)
    camera.bindings.update(bindings)
    for file in (execution/'EXECUTION.json', execution/'protocol.json'):
        camera.bindings[str(file.resolve())]=digest(file)
    return camera


def candidate_camera(manifest, sensors, candidate):
    """Resolve the official camera shared by the result video and its windowed review."""
    from .stage_source import load as load_source
    if not (candidate/'inputs/SOURCE.json').is_file():
        return None
    camera = load_replay_registered_camera(manifest, sensors, candidate)
    if camera is None:
        source = load_source(candidate/'inputs')
        source.verify_prepared(candidate/'prepared')
        camera = load_registered_camera(manifest, sensors, source)
    return camera


def nearest_archived_sample(clock,time):
    """One true archive state for the captured source instant, initial index -1."""
    upper=int(np.searchsorted(clock,time))
    if upper==0:
        return 0
    if upper==len(clock):
        return upper-1
    return upper if abs(clock[upper]-time)<abs(clock[upper-1]-time) else upper-1
