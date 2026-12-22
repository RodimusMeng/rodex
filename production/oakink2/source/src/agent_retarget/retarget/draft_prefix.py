"""Private sparse restart states for complete diagnostic drafts only.

The requested schedule remains authoritative. No suffix is inferred, no
parent is chosen here and an independent replay never resumes from a seed.
"""
import hashlib
import json
import numpy as np

from agent_retarget.common import verified_digest
from .execution import restore_integration_state

FILE = 'DRAFT_STATES.npz'
STRIDE = 100


def _bytes(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


class DraftPrefix:
    stride = STRIDE
    def __init__(self, scope, folders, *, prior_runtime=None, compatible_runtimes=()):
        self.prior_runtimes = tuple(dict.fromkeys(
            runtime for runtime in (prior_runtime,*compatible_runtimes) if runtime))
        self.scope = scope
        self.folders = folders
        self.states = []
        self.endpoints = []
        self.maxima = []
        self.reuse = None

    def _read(self, folder, conditions, initial, commands, ticks, stop, minimum):
        seal = json.loads((folder/'DRAFT_INPUT.json').read_bytes())
        path = folder/'EXECUTION.json'
        if verified_digest(path) != seal['report']:
            raise ValueError('Diagnostic prefix receipt changed.')
        report = json.loads(path.read_bytes())
        if (report.get('diagnostic_prefix_scope') not in conditions
                or report.get('scope') != 'full_control_draft_diagnostic'
                or report.get('status') != 'diagnostic_executed'
                or not report['full_source_coverage'] or report['failure']
                or report['independently_replayed'] is not False):
            return None
        for name in ('model.mjb','protocol.json','execution.npz','DRAFT_RESPONSE.npz',FILE):
            if verified_digest(folder/name) != report['input_sha256'][name]:
                raise ValueError('Diagnostic prefix artifact changed: '+name)
        protocol = json.loads((folder/'protocol.json').read_bytes())
        if (seal['reference']['sha256'] != protocol['reference_sha256']
                or seal['source_card']['sha256'] != self.scope['source']
                or self.scope['model'] != report['input_sha256']['model.mjb']):
            raise ValueError('Diagnostic prefix provenance changed.')
        with np.load(folder/'execution.npz',allow_pickle=False) as saved:
            if not _same(saved['initial_integration_state'],initial):
                return None
            old = saved['ctrl']
            holds = saved['ticks']
            if old.shape != commands.shape or holds.shape != ticks.shape:
                return None
            diff = np.flatnonzero(np.any(old != commands,axis=1) | (holds != ticks))
            count = min(stop, int(diff[0]) if diff.size else len(old))
            if count <= minimum:
                return None
            with np.load(folder/FILE,allow_pickle=False) as checkpoints:
                ends = checkpoints['endpoints']
                idx = int(np.searchsorted(ends,count,side='right'))-1
                if idx < 0 or ends[idx] <= minimum:
                    return None
                n = int(ends[idx])
                if not (_same(old[:n],commands[:n]) and _same(holds[:n],ticks[:n])):
                    return None
                return n, folder, seal['report'], report.get('first_physical_limit'), {
                    k:checkpoints[k][:idx+1] for k in ('states','endpoints','maxima')}

    def restore(self, model, initial, commands, ticks, clock, *, stop=None, minimum=0):
        # The scope already binds the package, physics configuration, model,
        # reset, source task and binding table. Match the exact sampled clock too.
        import mujoco
        identity = dict(self.scope,initial=_bytes(initial),clock=_bytes(clock),
                        engine=verified_digest(mujoco._functions.__file__))
        self.condition = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        conditions = {self.condition, *(
            hashlib.sha256(json.dumps(dict(identity,runtime=runtime),sort_keys=True).encode()).hexdigest()
            for runtime in self.prior_runtimes
        )}
        best = None
        for folder in self.folders:
            item = self._read(folder,conditions,initial,commands,ticks,
                              len(ticks) if stop is None else stop,minimum)
            if item:
                best = item
                minimum = item[0]
                if minimum == (len(ticks) if stop is None else stop):
                    break
        if best is None:
            return 0,None
        n,folder,sha,limit,checkpoints = best
        data = restore_integration_state(model,checkpoints['states'][-1])
        if stop is not None:
            self.probe_origin = dict(report_sha256=sha, through_s=float(clock[n]),
                                     first_physical_limit=limit if limit and limit['source_window_s'][1]<=clock[n] else None)
            return n,data
        self.endpoints = list(checkpoints['endpoints'])
        self.states = list(checkpoints['states'])
        self.maxima = list(checkpoints['maxima'])
        self.folder = folder
        self.limit = limit if limit and limit['source_window_s'][1] <= clock[n] else None
        self.reuse = dict(report_sha256=sha,source_draft=folder.name,controls=n,
                          microsteps=int(ticks[:n].sum()),through_s=float(clock[n]))
        return n,data

    def hydrate(self, executor, response):
        n = self.reuse['controls']
        with np.load(self.folder/'execution.npz',allow_pickle=False) as a, \
             np.load(self.folder/'DRAFT_RESPONSE.npz',allow_pickle=False) as b:
            if (not np.array_equal(b['object_ids'],list(response.objects))
                    or not np.array_equal(b['groups'],response.groups)
                    or not _same(a['reference_source_time_s'][:n],b['source_time_s'][:n])
                    or not _same(a['qpos'][n-1],executor.data.qpos)
                    or not _same(a['qvel'][n-1],executor.data.qvel)
                    or a['time_s'][n-1] != executor.data.time):
                raise ValueError('Inconsistent diagnostic state and measurement boundary.')
            for k in executor.rows:
                executor.rows[k].extend(a[k][:n])
            response.forces.extend(b['wrench_world_com'][:n])
            response.loaded.extend(b['contact_loaded'][:n])
            # Older prefixes contain only aggregate hand wrenches. Never
            # advertise unloaded fingers in an unmeasured part of a draft.
            if 'hand_rows' in b:
                rows = b['hand_rows']
                response.hand_start = min(n, int(b['hand_start']))
                response.hand_rows.extend(rows[rows[:, 0] < n].tolist())
            else:
                response.hand_start = n
        executor.microsteps = self.reuse['microsteps']
        executor.maximum_penetration_m,executor.maximum_joint_limit_violation = self.maxima[-1]
        return self.limit

    def capture(self, n, executor):
        self.endpoints.append(n)
        self.states.append(executor.completed_integration_state.copy())
        self.maxima.append((executor.maximum_penetration_m,executor.maximum_joint_limit_violation))

    def seal(self, output, report):
        path = output/FILE
        np.savez_compressed(path, endpoints=self.endpoints, states=self.states,maxima=self.maxima)
        report['input_sha256'][FILE] = verified_digest(path)
        report['diagnostic_prefix_scope'] = self.condition
        if self.reuse:
            report['reused_diagnostic_prefix'] = self.reuse
            report['new_primary_solver_microsteps'] = report['microsteps']-self.reuse['microsteps']
