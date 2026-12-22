"""Host tools for RUA's raw-observation stage, backed by real sensor images.

The generated program receives JSON values and image handles. Filesystem paths
stay with the model broker, which resolves only images actually requested in
this stage. This is a capability API, not an OS sandbox or a complete agent.
"""
from pathlib import Path
import json
import time

from . import observations
from .rgbd_contract import relative_file
from .visual_evidence import prepare, write


from contextlib import contextmanager


@contextmanager
def _bound_hashes(directory):
    """Hash every raw frame, resolving direct names relative to one pinned directory."""
    import hashlib, os, stat
    root = Path(directory).resolve(strict=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        def sensor_hash(name):
            if not isinstance(name, str) or '/' in name or name in ('', '.', '..'):
                return observations.sha256(relative_file(directory, name))
            try:
                fileno = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            except OSError:
                return observations.sha256(relative_file(directory, name))
            with os.fdopen(fileno,'rb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError('Sensor input must be a regular file')
                return hashlib.file_digest(stream,'sha256').hexdigest()
        yield sensor_hash
        if root != Path(directory).resolve(strict=True) or not os.path.samestat(os.fstat(fd), root.stat()):
            raise ValueError('Source directory changed during input binding')
    finally:
        os.close(fd)


class ObservationTools:
    def __init__(self, manifest, output, *, prompt=None, max_queries=4, max_frames=32, frames_per_query=8,
                 resume=False, extend_for_new_queries=False):
        self._manifest = Path(manifest).resolve()
        self._data = observations.load(self._manifest)
        self._output = Path(output).resolve()
        if self._manifest.is_relative_to(self._output) or self._output.is_relative_to(self._manifest.parent):
            raise ValueError('Evidence output must be separate from raw input')
        if any(type(n) is not int or n < 1 for n in (max_queries, max_frames, frames_per_query)):
            raise ValueError('Host must set positive observation budgets')
        self._context = observations.context(self._data)
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError('An explicit nonempty task prompt is required')
            self._context['prompt'] = prompt
        if not self._context['prompt']:
            raise ValueError('Legacy sensor inputs need a task prompt from the host')
        self._limits = dict(max_queries=max_queries, max_frames=max_frames, frames_per_query=frames_per_query)
        self._initial_limits = self._limits.copy()
        self._extend_for_new_queries = extend_for_new_queries
        self._budget_extensions = []
        self._manifest_sha256 = observations.sha256(self._manifest)
        self._inputs = []
        with _bound_hashes(self._manifest.parent) as file_hash:
            for i, frame in enumerate(self._data['frames']):
                depth = observations.depth_info(self._data, i)
                self._inputs.append(dict(rgb=file_hash(frame['rgb']),
                                         depth=file_hash(depth['file']) if depth else None))
        if resume:
            self._restore()
            return
        self._output.mkdir(parents=True, exist_ok=False)
        self._events = []
        self._images = {}
        self._frames_read = 0
        write(self._output/'CONTEXT.json', self._context)
        write(self._output/'INPUT_BINDING.json', dict(manifest_sha256=self._manifest_sha256, frames=self._inputs))
        write(self._output/'TOOL_POLICY.json', dict(
            tools={'inspect_frames': 'Read specified source frames and available registered depth'},
            limits=self._limits, mutable_objects=['observation hypotheses in caller workspace'],
            immutable_objects=['raw RGB/Depth', 'calibration', 'source clock'],
            output_contract='JSON observational evidence and broker-only image handles; not executable motion',
            does_not_expose=['dataset identities', 'GT motion', 'evaluation results', 'simulator state', 'host paths'],
            os_sandbox=False))

    def _restore(self):
        """Restore only verified read-only observations; never replay tool effects."""
        read=lambda name:json.loads((self._output/name).read_text())
        if read('CONTEXT.json')!=self._context or read('TOOL_POLICY.json')['limits']!=self._limits:
            raise ValueError('Observation context or budget changed on resume')
        if read('INPUT_BINDING.json')!=dict(manifest_sha256=self._manifest_sha256,frames=self._inputs):
            raise ValueError('Raw sensor input changed on resume')
        extension_path = self._output/'BUDGET_EXTENSIONS.json'
        if extension_path.is_file():
            self._budget_extensions = read(extension_path.name)
            original_policy = observations.sha256(self._output/'TOOL_POLICY.json')
            for entry in self._budget_extensions:
                if (entry['original_tool_policy_sha256'] != original_policy
                        or entry['manifest_sha256'] != self._manifest_sha256
                        or entry['previous_limits'] != self._limits):
                    raise ValueError('Observation budget extension does not match the original stage')
                self._limits = self._extended_limits(self._limits, **entry['additional'])
        self._events=read('TOOL_TRACE.json') if (self._output/'TOOL_TRACE.json').exists() else []
        self._images={};self._frames_read=0
        for number,event in enumerate(self._events):
            if event['tool']!='inspect_frames':raise ValueError('Unexpected saved observation tool')
            query=self._output/f'query_{number:03d}'
            receipt=prepare(self._manifest,query,indices=event['arguments']['indices'])
            records=[]
            for sample in receipt['samples']:
                handle=f'image_{len(self._images):04d}'
                self._images[handle]=(query/sample['image'],sample['image_sha256'])
                records.append(dict(frame_index=sample['index'],source_time_s=sample['source_time_s'],
                    image_handle=handle,image_sha256=sample['image_sha256'],depth_source=sample['depth_source'],
                    depth_valid_fraction=sample['depth_valid_fraction'],metric_depth_grid_6x8=sample['metric_depth_grid_6x8']))
            self._frames_read+=len(records)
            if records!=event['result']['frames']:raise ValueError('Saved public evidence differs from verified images')
        if len(self._events)>self._limits['max_queries'] or self._frames_read>self._limits['max_frames']:
            raise ValueError('Saved observation use exceeds the recorded budget')

    @staticmethod
    def _extended_limits(current, max_queries, max_frames):
        additions = dict(max_queries=max_queries, max_frames=max_frames)
        if (any(type(n) is not int or n < 0 for n in additions.values())
                or not any(additions.values())):
            raise ValueError('An observation budget extension must add time-window queries or frames')
        return {key: value + additions.get(key, 0) for key, value in current.items()}

    def extend_budget(self, *, max_queries, max_frames, reason):
        """Record a host-authorized extension of the same read-only source."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Give the observation recovery reason')
        additional = dict(max_queries=max_queries, max_frames=max_frames)
        limits = self._extended_limits(self._limits, **additional)
        for entry in self._budget_extensions:
            if entry['reason'] == reason:
                if entry['additional'] != additional:
                    raise ValueError('A recorded observation extension is immutable')
                return dict(limits=self._limits.copy(), already_read_frames=self._frames_read)
        record = dict(previous_limits=self._limits, additional=additional, reason=reason,
                      original_tool_policy_sha256=observations.sha256(self._output/'TOOL_POLICY.json'),
                      manifest_sha256=self._manifest_sha256, queries_used=len(self._events),
                      frames_read=self._frames_read, created_unix_s=time.time())
        extensions = [*self._budget_extensions, record]
        write(self._output/'BUDGET_EXTENSIONS.json', extensions)
        self._budget_extensions, self._limits = extensions, limits
        return dict(limits=limits.copy(), already_read_frames=self._frames_read)

    def context(self):
        # A returned object cannot mutate the next call's host-side state.
        limits = self._initial_limits if self._extend_for_new_queries else self._limits
        return json.loads(json.dumps(dict(self._context, observation_budget=limits)))

    def inspect_frames(self, indices, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('State the observation question for the requested frames')
        if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
            raise ValueError('A nonempty list of integer source indices is required')
        if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(self._inputs):
            raise ValueError('Frame indices must be unique and inside the full source')
        if observations.sha256(self._manifest) != self._manifest_sha256:
            raise ValueError('Source manifest changed during this stage')
        for i in indices:
            frame = self._data['frames'][i]
            depth = observations.depth_info(self._data, i)
            actual = dict(rgb=observations.sha256(relative_file(self._manifest.parent, frame['rgb'])),
                          depth=observations.sha256(relative_file(self._manifest.parent, depth['file'])) if depth else None)
            if actual != self._inputs[i]:
                raise ValueError('Sensor bytes changed after stage input binding')
        for event in self._events:
            existing = {row['frame_index']: row for row in event['result']['frames']}
            if all(i in existing for i in indices):
                frames = [existing[i] for i in indices]
                self.broker_images([row['image_handle'] for row in frames])
                result = json.loads(json.dumps(dict(event['result'], frames=frames)))
                return dict(result, reused_prior_query=True,
                            remaining_queries=self._limits['max_queries']-len(self._events),
                            remaining_frames=self._limits['max_frames']-self._frames_read)
        if len(indices) > self._limits['frames_per_query']:
            raise ValueError('Request at most '+str(self._limits['frames_per_query'])+' frames per observation')
        remaining_queries = self._limits['max_queries'] - len(self._events)
        remaining_frames = self._limits['max_frames'] - self._frames_read
        if self._extend_for_new_queries and (not remaining_queries or len(indices) > remaining_frames):
            self.extend_budget(max_queries=4, max_frames=4*self._limits['frames_per_query'],
                               reason=f'Continue source review at query {len(self._events)} after recorded observations')
            remaining_queries = self._limits['max_queries'] - len(self._events)
            remaining_frames = self._limits['max_frames'] - self._frames_read
        if not remaining_queries or len(indices) > remaining_frames:
            raise ValueError(f'Raw observation budget exhausted for this request: {remaining_queries} queries and '
                             f'{remaining_frames} frames remain. Recall previously observed frames by their existing handles.')
        query = self._output / f'query_{len(self._events):03d}'
        receipt = prepare(self._manifest, query, indices=indices)
        records = []
        for sample in receipt['samples']:
            if dict(rgb=sample['rgb_sha256'], depth=sample['depth_sha256']) != self._inputs[sample['index']]:
                raise ValueError('Sensor input changed while evidence was being prepared')
            handle = f'image_{len(self._images):04d}'
            self._images[handle] = (query/sample['image'], sample['image_sha256'])
            # Explicit projection: paths and source/dataset IDs do not cross.
            records.append(dict(frame_index=sample['index'], source_time_s=sample['source_time_s'],
                                image_handle=handle, image_sha256=sample['image_sha256'],
                                depth_source=sample['depth_source'], depth_valid_fraction=sample['depth_valid_fraction'],
                                metric_depth_grid_6x8=sample['metric_depth_grid_6x8']))
        self._frames_read += len(indices)
        result = dict(frames=records, depth_display_range_m=receipt['depth_display_range_m'],
                      remaining_queries=self._limits['max_queries']-len(self._events)-1,
                      remaining_frames=self._limits['max_frames']-self._frames_read,
                      authority='Original RGB and available sensor/estimated depth; no GT pose or task label')
        self._events.append(dict(tool='inspect_frames', arguments=dict(indices=indices, reason=reason), result=result))
        write(self._output/'TOOL_TRACE.json', self._events)
        return result

    def broker_images(self, handles):
        """Host-only method, deliberately absent from the program tool registry."""
        paths = []
        for handle in handles:
            if handle not in self._images:
                raise ValueError('Image handle was not issued by this observation stage')
            path, signature = self._images[handle]
            if observations.sha256(path) != signature:
                raise ValueError('Requested evidence image changed')
            paths.append(path)
        return paths

    def image_records(self):
        """Broker-visible evidence actually produced by successful tool queries."""
        return json.loads(json.dumps([row for event in self._events for row in event['result']['frames']]))
