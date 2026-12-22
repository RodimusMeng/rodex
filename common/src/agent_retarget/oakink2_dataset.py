"""Source-separated interaction windows from complete released OakInk2 motion.

Official per-hand primitive/object labels are supervision, not deployment inputs.
This loader prepares data; it neither trains a policy nor certifies task success.
"""
import copy, json, hashlib, io, os
from pathlib import Path
import numpy as np

class OakInk2InteractionDataset:
    def __init__(self, dataset_root, split, source_ids=None, scope='dataset', allow_partial=False, required_modalities=None, registry_path=None, *, remote=False):
        if split not in ('train', 'validation', 'test'): raise ValueError('Unknown source split')
        if scope not in ('dataset', 'cohort', 'full_release'): raise ValueError('Unknown dataset scope')
        self.remote = remote or (os.environ.get('OAKINK2_REMOTE') == '1'
                                 and Path(dataset_root).name == 'oakink2' and scope == 'dataset'
                                 and registry_path is None)
        if self.remote:
            from .oakink2_remote import OakInk2Remote

            if scope != 'dataset' or registry_path is not None:
                raise ValueError('Use the verified full remote registry for OakInk2')
            self.root = OakInk2Remote()
        else:
            self.root = Path(dataset_root)
        self.split = split
        self._registry = None
        if scope == 'dataset':
            registry_path = Path(registry_path) if registry_path is not None else self.root / 'dataset.json'
            if not self.remote and not registry_path.exists(): raise ValueError('Unified dataset is still being prepared; no fallback to a pilot subset')
            self._registry = json.loads(registry_path.read_text())
            if self._registry.get('schema_version') == 'oakink2-source-dataset-v2':
                if not self._registry.get('material_complete'):
                    raise ValueError('Unified dataset has not passed material checks')
                windows = json.loads(self._verified_bytes(self._registry['window_index'],self._registry['window_index_sha256']))
                sources = json.loads(self._verified_bytes(self._registry['source_index'],self._registry['source_index_sha256']))
                if required_modalities is None:
                    required_modalities = (('motion','hand_geometry','camera','body_context','task_context',
                                             'rgb','annotation','assets') if self.remote else ('motion',))
                requested = set(required_modalities)
                if not requested <= {'motion', 'hand_geometry', 'camera', 'body_context', 'task_context', 'rgb', 'annotation', 'assets'}:
                    raise ValueError('Unknown required modality')
                relevant = [r for r in self._registry['sources'] if r['split'] == split and
                            (source_ids is None or r['source_sequence'] in source_ids)]
                missing = [(r['source_sequence'], m) for r in relevant for m in requested
                           if not r['modalities'].get(m, {}).get('verified')]
                if missing: raise ValueError('Required modalities unavailable: ' + repr(missing[:10]))
            elif not self._registry.get('complete'):
                raise ValueError('Unified dataset has not passed all source/modality checks')
            scope = 'full_release'
        self.scope = scope
        self._records_by_source = {r['source_sequence']: r for r in (self._registry or {}).get('sources', [])}
        historical_catalog = self.root / 'catalog/cohort.json'
        self._historical_sources = {r['source_sequence'] for r in json.loads(historical_catalog.read_text())['rows']} if historical_catalog.exists() else set()
        if self._registry:self._historical_sources.update(r['source_sequence'] for r in self._registry['sources'] if r.get('historical_exposure'))
        legacy = json.loads((self.root / 'catalog/training_windows.json').read_text()) if scope == 'cohort' else {'rows': []}
        complete = self.root / 'catalog/complete_training_windows.json'
        if scope == 'full_release':
            window_path = self._registry['window_index'] if self._registry else 'catalog/full_release_training_windows.json'
            catalog = windows if self._records_by_source and self._registry.get('schema_version') == 'oakink2-source-dataset-v2' else json.loads((self.root / window_path).read_text())
            if not allow_partial and not catalog.get('material_complete'):
                raise ValueError('Full release is still being prepared; partial material is never silently treated as all data')
        else:
            catalog = json.loads(complete.read_text()) if complete.exists() else legacy
        covered = {r['source_sequence'] for r in catalog['rows']}
        if scope == 'cohort': catalog['rows'] += [r for r in legacy['rows'] if r['source_sequence'] not in covered]
        # The default is the outcome-independent cohort, excluding debug sources.
        if source_ids is None:
            source_catalog = 'sources.json' if scope == 'full_release' else 'cohort.json'
            source_ids = (list(self._records_by_source) if self.remote else
                          [x['source_sequence'] for x in json.loads((self.root / 'catalog' / source_catalog).read_text())['rows']])
        allowed = set(source_ids)
        self.rows = [r for r in catalog['rows'] if r['split'] == split
                     and (allowed is None or r['source_sequence'] in allowed)
                     and (self.remote or ((self.root / 'sequences' / r['source_sequence'] / 'AUDIT.json').exists()
                                          and (self.root / 'sequences' / r['source_sequence'] / 'motion.npz').exists()))]
        self.source_sequences = sorted({r['source_sequence'] for r in self.rows})
        if scope == 'full_release' and not allow_partial:
            full_sources = (sources if self.remote else json.loads((self.root / 'catalog/sources.json').read_text()))['rows']
            expected = {r['source_sequence'] for r in full_sources if r.get('split', split) == split and r['source_sequence'] in allowed}
            if set(self.source_sequences) != expected: raise ValueError('Full-release source files/windows missing; refusing silent subset')
        self._source = None; self._geometry = None; self._primitives = None
    def _verify_file(self, relative, expected):
        path=(self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):raise ValueError('Dataset file escapes canonical root')
        with path.open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:raise ValueError('Dataset integrity mismatch: '+relative)
    def _verified_bytes(self, relative, expected):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError('Dataset file escapes canonical root')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Dataset integrity mismatch: '+relative)
        return data
    def _remote_role(self, source, role):
        record = self._records_by_source[source]
        return self._verified_bytes(record['files'][role], record['file_hashes'][role])
    def __len__(self): return len(self.rows)
    def modality_availability(self, source):
        if source not in self.source_sequences: raise ValueError('Source outside this split/cohort')
        if self._registry and self._registry.get('schema_version') == 'oakink2-source-dataset-v2':
            return copy.deepcopy(next(r['modalities'] for r in self._registry['sources'] if r['source_sequence'] == source))
        folder = self.root / 'sequences' / source
        return {m: dict(verified=(folder / p).exists(), verification_scope='Legacy presence check only')
                for m, p in dict(motion='motion.npz', hand_geometry='hand_geometry.npz', rgb='rgb_archive_index.json').items()}
    def _load(self, source):
        if source == self._source: return
        folder = self.root / 'sequences' / source
        if self.remote:
            with np.load(io.BytesIO(self._remote_role(source, 'motion')), allow_pickle=False) as z:
                self._arrays = {k: z[k] for k in z.files}
            with np.load(io.BytesIO(self._remote_role(source, 'hand_geometry')), allow_pickle=False) as z:
                self._geometry = {k: z[k] for k in z.files}
            self._primitives = []
            self._context = json.loads(self._remote_role(source, 'task_context'))
            if self._context['source_sequence'] != source or self._context['split'] != self.split:
                raise ValueError('Task context does not match the current source and split')
            self._source = source
            self._rgb_camera = None
            return
        if self._registry and self._registry.get('schema_version') == 'oakink2-source-dataset-v2':
            record=next(r for r in self._registry['sources'] if r['source_sequence']==source)
            for role in ('motion','hand_geometry','task_context'):
                self._verify_file(record['files'][role],record['file_hashes'][role])
        with np.load(folder / 'motion.npz', allow_pickle=False) as z:
            self._arrays = {k: z[k] for k in z.files}
        geometry = folder / 'hand_geometry.npz'
        if geometry.exists():
            with np.load(geometry, allow_pickle=False) as z:
                self._geometry = {k: z[k] for k in z.files}
        else:
            self._geometry = None
        self._primitives = json.loads((folder / 'primitives.json').read_text())
        context = self.root / next(r for r in self._registry['sources'] if r['source_sequence'] == source)['files']['task_context'] if self._registry else folder / ('release_task_context.json' if self.scope == 'full_release' else 'task_context.json')
        self._context = json.loads(context.read_text()) if context.exists() else None
        if self._context is not None:
            assert self._context['source_sequence'] == source and self._context['split'] == self.split
        self._source = source
        self._rgb_index = None; self._rgb_camera = None
    def __getitem__(self, index):
        return self._sample(self.rows[index])
    def get_complete_sequence(self, source):
        """Full motion with masks, for long-context training; no primitive resets."""
        if source not in self.source_sequences: raise ValueError('Source outside this split/cohort')
        self._load(source)
        frames = self._arrays['frame_ids']
        return self._sample(dict(window_id=source + '#complete', source_sequence=source,
                                 frames_inclusive=[int(frames[0]), int(frames[-1])]))
    def chronological_windows(self, source):
        if source not in self.source_sequences: raise ValueError('Source outside this split/cohort')
        return sorted([r for r in self.rows if r['source_sequence'] == source], key=lambda r: r['frames_inclusive'][0])
    def get_camera_sequence(self, source):
        """Official image IDs and per-view calibration aligned to source motion."""
        if source not in self.source_sequences: raise ValueError('Source outside this split/cohort')
        self._load(source)
        if self.remote:
            with np.load(io.BytesIO(self._remote_role(source, 'camera')), allow_pickle=False) as archive:
                result = {k: archive[k].copy() for k in archive.files}
            result['metadata'] = json.loads(self._remote_role(source, 'camera_metadata'))
            np.testing.assert_array_equal(self._arrays['frame_ids'][result['motion_array_indices']], result['image_frame_ids'])
            return result
        folder = self.root / 'sequences' / source
        if self._registry and self._registry.get('schema_version') == 'oakink2-source-dataset-v2':
            record=next(r for r in self._registry['sources'] if r['source_sequence']==source)
            for role in ('camera','camera_metadata'):self._verify_file(record['files'][role],record['file_hashes'][role])
        with np.load(folder / 'camera.npz', allow_pickle=False) as archive:
            result = {k: archive[k].copy() for k in archive.files}
        result['metadata'] = json.loads((folder / 'camera.json').read_text())
        np.testing.assert_array_equal(self._arrays['frame_ids'][result['motion_array_indices']], result['image_frame_ids'])
        return result
    def get_body_context(self, source):
        """Released whole-body context, separate from robot action supervision."""
        if source not in self.source_sequences: raise ValueError('Source outside this split/cohort')
        if self.remote:
            with np.load(io.BytesIO(self._remote_role(source, 'body_context')), allow_pickle=False) as archive:
                return {k: archive[k].copy() for k in archive.files}
        if self._registry and self._registry.get('schema_version') == 'oakink2-source-dataset-v2':
            record=next(r for r in self._registry['sources'] if r['source_sequence']==source)
            self._verify_file(record['files']['body_context'],record['file_hashes']['body_context'])
        with np.load(self.root / 'sequences' / source / 'body_context.npz', allow_pickle=False) as archive:
            return {k: archive[k].copy() for k in archive.files}
    def get_rgb_image(self, source, frame_id, camera_name):
        """Full-resolution original image with exact calibration, no extraction tree.

        Requires the full-release verified archive index; preview videos are never
        substituted for training images. Image decoding is an optional dependency.
        """
        import hashlib, io
        from PIL import Image
        if source not in self.source_sequences: raise ValueError('Source outside this split/scope')
        if self._registry and self._registry.get('schema_version') == 'oakink2-source-dataset-v2' and not self.modality_availability(source)['rgb']['verified']:
            raise ValueError('Original RGB archive is not verified for this source; motion remains available')
        self._load(source)
        if self.remote:
            if self._rgb_camera is None:
                self._rgb_camera = self.get_camera_sequence(source)
            camera = self._rgb_camera
            path = f'{source}/{int(frame_id)}/{camera_name}'
            member = self.root.image_info(path)
            encoded = self.root.fetch('rgb', path)
            if len(encoded) != member['bytes']:
                raise ValueError('Remote image size differs from its original archive index')
            index = member['camera_array_index']
            view = list(camera['camera_names']).index(camera_name)
            if int(camera['image_frame_ids'][index]) != int(frame_id):
                raise ValueError('Remote image does not match its calibration frame')
            with Image.open(io.BytesIO(encoded)) as image:
                rgb = np.asarray(image.convert('RGB'))
            return dict(image_rgb=rgb, source_sequence=source, source_frame_id=int(frame_id), camera_name=camera_name,
                        source_time_s=float(camera['source_time_s'][index]),
                        intrinsics=camera['intrinsics'][index,view].copy(),
                        extrinsics=camera['extrinsics'][index,view].copy(), archive_member=member['archive_member'],
                        encoded_image_sha256=hashlib.sha256(encoded).hexdigest(), original_rgb=True)
        if self._rgb_index is None:
            index_path = self.root / 'sequences' / source / 'rgb_archive_index.json'
            key = hashlib.sha256(source.encode()).hexdigest()[:16]
            audit_path = self.root.parents[1] / 'outputs/archive/datasets/oakink2/preparation_20261009/full_release/rgb' / key / 'AUDIT.json'
            audit = json.loads(audit_path.read_text())
            assert hashlib.sha256(index_path.read_bytes()).hexdigest() == audit['image_index_sha256']
            self._rgb_index = json.loads(index_path.read_text())
            assert self._rgb_index['source_sequence'] == source
            archive = self.root / 'raw/data' / (source + '.tar')
            verification = json.loads(archive.with_suffix('.tar.RELEASE_AUDIT.json').read_text())
            assert verification['sha256'] == self._rgb_index['archive_sha256']
            assert archive.stat().st_size == verification['bytes'] == self._rgb_index['archive_bytes']
            self._rgb_camera = self.get_camera_sequence(source)
        entry = self._rgb_index['frames'][str(int(frame_id))]
        member = entry['views'][camera_name]; offset = member['offset_data']; count = member['bytes']
        archive = self.root / 'raw/data' / (source + '.tar')
        assert 0 <= offset and count > 0 and offset + count <= self._rgb_index['archive_bytes']
        with archive.open('rb') as stream:
            stream.seek(offset); encoded = stream.read(count)
        assert len(encoded) == count
        image = np.asarray(Image.open(io.BytesIO(encoded)).convert('RGB'))
        camera = self._rgb_camera; index = entry['camera_array_index']
        view = list(camera['camera_names']).index(camera_name)
        assert int(camera['image_frame_ids'][index]) == int(frame_id)
        return dict(image_rgb=image, source_sequence=source, source_frame_id=int(frame_id), camera_name=camera_name,
            source_time_s=float(camera['source_time_s'][index]), intrinsics=camera['intrinsics'][index,view].copy(),
            extrinsics=camera['extrinsics'][index,view].copy(), archive_member=member['archive_member'],
            encoded_image_sha256=hashlib.sha256(encoded).hexdigest(), original_rgb=True)
    def get_official_annotation(self, source):
        """Verified original release pickle bytes for the selected source."""
        if not self.remote or source not in self.source_sequences:
            raise ValueError('Choose a source in the remote training split')
        entry = self._records_by_source[source]['modalities']['annotation']
        content = self.root.fetch('file', entry['file'])
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError('Official annotation digest mismatch')
        return content
    def get_asset_inventory(self, source):
        if not self.remote or source not in self.source_sequences:
            raise ValueError('Choose a source in the remote training split')
        return copy.deepcopy(self._records_by_source[source]['remote_assets'])
    def get_asset(self, source, object_id, member):
        """Stream an exact, registered asset member or accompanying material."""
        inventory = self.get_asset_inventory(source)
        if member not in inventory[object_id]['members']:
            raise ValueError('Asset is not bound to this object and source')
        return self.root.fetch('member', member['archive'] + '/' + member['member'])
    def _sample(self, row):
        self._load(row['source_sequence']); raw = self._arrays
        lo, hi = row['frames_inclusive']; start, end = np.searchsorted(raw['frame_ids'], [lo, hi])
        end = np.searchsorted(raw['frame_ids'], hi, side='right'); cut = slice(start, end)
        frames = raw['frame_ids'][cut]; objects = list(raw['object_ids']); labels = []; phase_labels = []
        semantic = self._context.get('segments') if self._context is not None else None
        for primitive in semantic or self._primitives:
            for phase, intervals in primitive.get('official_extended_intervals', {}).items():
                for hand, interval in zip(('left', 'right'), intervals):
                    if interval is None: continue
                    mask = (frames >= interval[0]) & (frames < interval[1])
                    if mask.any(): phase_labels.append(dict(segment_id=primitive.get('segment_id'), hand=hand,
                        phase=phase, source_interval_half_open=list(interval), frame_mask=mask,
                        provenance='Official program_extension; uniform variants remain distinct, not inferred contact'))
            for hand in ('left', 'right'):
                interval = primitive['hand_intervals_half_open'][hand] if semantic else primitive['hand_intervals_inclusive'][hand]
                if interval is None: continue
                mask = (frames >= interval[0]) & (frames < interval[1])
                if mask.any():
                    suffix = 'lh' if hand == 'left' else 'rh'; a = primitive['annotation']
                    labels.append(dict(primitive_index=int(primitive['segment_id'].rsplit('@', 1)[1]) if semantic else primitive['primitive_index'], hand=hand,
                                       segment_id=primitive.get('segment_id'),
                                       official_primitive_identifier=primitive.get('official_primitive_identifier'),
                                       transient=primitive.get('transient', a['primitive'] in ['hold', 'rearrange', 'swap']),
                                       description=primitive.get('description'), pdg_vertex=primitive.get('pdg_vertex'),
                                       primitive=a['primitive_' + suffix], interaction_mode=a['interaction_mode'],
                                       object_ids=a['obj_list_' + suffix], frame_mask=mask))
        result = dict(window_id=row['window_id'], source_sequence=row['source_sequence'], split=self.split,
                      frame_ids=frames.copy(), reference_time_s=(frames - frames[0]) / 120.,
                      source_time_s=(frames - raw['frame_ids'][0]) / 120.,
                      time_convention='reference_time_s is window-local; source_time_s retains full-source clock; frame_ids remain original.',
                      object_ids=objects, object_transforms=raw['object_transforms'][cut].copy(),
                      hand_quaternions_wxyz=np.stack([raw['lh__pose_coeffs'][cut], raw['rh__pose_coeffs'][cut]], axis=1),
                      hand_wrist_world_m=np.stack([raw['lh__tsl'][cut], raw['rh__tsl'][cut]], axis=1),
                      official_interaction_labels=labels,
                      official_extended_phase_labels=phase_labels,
                      label_provenance='Official per-hand primitive/roles/object IDs. No measured contact, force or tactile labels.')
        if 'lh__betas' in raw:
            result['hand_shape_betas'] = np.stack([raw['lh__betas'][cut], raw['rh__betas'][cut]], axis=1).copy()
        if self._geometry is not None:
            result['hand_joints_world_m'] = np.stack([self._geometry['left_joints'][cut], self._geometry['right_joints'][cut]], axis=1)
        result['official_source_task_context'] = copy.deepcopy(self._context)
        result['task_target'] = self._context.get('task_target') if self._context is not None else None
        result['historical_exposure'] = row['source_sequence'] in self._historical_sources or bool(self._context and self._context.get('historical_exposure'))
        result['context_use'] = 'Offline supervision: official dependency graph/descriptions/parts. Never use ground-truth phase labels as deployment observations.'
        return result
