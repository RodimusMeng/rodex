"""Host-only contracts for same-initial-state offline repair, not recovery."""
from pathlib import Path
import time
import math
import json

from agent_retarget.rgbd.visual_evidence import write


DEFAULTS = dict(max_rounds=3, max_hypotheses=3, max_probes=64,
                max_full_solves_per_round=2, max_model_calls=24,
                wall_s=86400, session_rounds=4)


def configuration(value):
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):
        raise ValueError('Unknown offline repair host option')
    result = {**DEFAULTS, **value}
    for key, number in result.items():
        if key == 'wall_s':
            if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
                raise ValueError('A finite positive repair wall budget is required')
        elif type(number) is not int or number < 1:
            raise ValueError('Positive integer repair budgets are required')
    return result


def complete(report):
    return bool(report.get('full_source_coverage') and report.get('independently_replayed')
                and not report.get('failure') and report.get('replay', {}).get('verified'))


def prefer(candidate, parent):
    """Frozen public choice: fidelity first, then Pareto tracking improvement.

    Never combine meters and radians or consult private evaluator output.
    The return value selects a search parent, not an official success verdict.
    """
    for row in (candidate, parent):
        for key in ('mean_position_m', 'mean_rotation_rad'):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                return False
    if not candidate['physical_valid']:
        return False
    if (candidate['mean_position_m'] > parent['mean_position_m'] or
            candidate['mean_rotation_rad'] > parent['mean_rotation_rad']):
        return False
    # A physically valid execution may replace a physically invalid search
    # parent only with no regression in either public tracking measure.
    # This selects a parent, not a successful task or a passed review.
    if not parent['physical_valid']:
        return True
    if candidate['source_review_passed'] != parent['source_review_passed']:
        return candidate['source_review_passed'] is True
    return (candidate['mean_position_m'] <= parent['mean_position_m']
            and candidate['mean_rotation_rad'] <= parent['mean_rotation_rad']
            and (candidate['mean_position_m'] < parent['mean_position_m']
                 or candidate['mean_rotation_rad'] < parent['mean_rotation_rad']))


class Budget:
    """Reserve physical work before execution; never refund an unknown failure.

    C0 counts search rollouts. R0 counts one whole control replay. Actual new
    work and attributed historical baseline work are recorded separately.
    Wall deadline is checked at tool/model boundaries and planner windows.
    """
    def __init__(self, c0, r0, options, output, *, carry_from=None, started_unix_s=None):
        if any(type(v) is not int or v <= 0 for v in (c0, r0)):
            raise ValueError('Complete baseline search/replay counters are required')
        self.c0, self.r0 = c0, r0
        self.limit = 3*c0+6*r0
        self.baseline = c0+2*r0
        self.options, self.output = options, Path(output)
        self.started = time.monotonic()
        self.started_unix_s = time.time()
        self.reserved = 0
        self.actual = 0
        self.calls = 0
        self.rows = []
        if carry_from is not None:
            prior = json.loads(Path(carry_from).read_text())
            if (prior.get('schema') != 'dex-offline-repair-budget-v1'
                    or prior['limits'] != options or prior['limit_microsteps'] != self.limit
                    or prior['attributed_baseline_microsteps'] != self.baseline):
                raise ValueError('Infrastructure retry cannot change frozen budgets')
            rows = prior['work']
            if not isinstance(rows, list):
                raise ValueError('Invalid prior physical work ledger')
            charged = actual = 0
            for row in rows:
                maximum, measured = row['reserved_microsteps'], row['actual_microsteps']
                if (type(maximum) is not int or maximum <= 0
                        or not isinstance(row['status'], str) or not row['status']
                        or row['status'] == 'reserved'
                        or (measured is not None and (type(measured) is not int
                            or not 0 <= measured <= maximum))):
                    raise ValueError('Retry requires a settled, valid physical work ledger')
                charged += maximum if measured is None else measured
                actual += measured or 0
            calls = prior['model_calls']
            if (charged != prior['new_charged_microsteps'] or actual != prior['new_known_microsteps']
                    or type(calls) is not int or not 0 <= calls <= options['max_model_calls']
                    or self.baseline + charged > self.limit):
                raise ValueError('Infrastructure carry counters do not match work evidence')
            epoch = prior.get('started_unix_s', started_unix_s)
            if (type(epoch) not in (int, float) or not math.isfinite(epoch)
                    or epoch <= 0 or epoch > self.started_unix_s):
                raise ValueError('Original wall-clock origin is required for retry')
            elapsed = self.started_unix_s - epoch
            if elapsed < prior['wall_s']:
                raise ValueError('Infrastructure retry cannot refund elapsed wall time')
            self.started -= elapsed
            self.started_unix_s = epoch
            self.reserved, self.actual, self.calls, self.rows = charged, actual, calls, rows
            self.check()
        self.save()

    def check(self):
        if time.monotonic()-self.started >= self.options['wall_s']:
            raise TimeoutError('Frozen offline repair wall budget exhausted')

    def model_call(self):
        self.check()
        if self.calls >= self.options['max_model_calls']:
            raise ValueError('Frozen repair model request budget exhausted')
        self.calls += 1
        self.save()

    def reserve(self, kind, maximum, *, preserve_full=False):
        self.check()
        if type(maximum) is not int or maximum <= 0:
            raise ValueError('A positive integer physical reservation is required')
        keep = self.c0+2*self.r0 if preserve_full else 0
        if self.baseline+self.reserved+maximum+keep > self.limit:
            raise ValueError('Insufficient numerical budget including full validation reserve')
        self.reserved += maximum
        token = len(self.rows)
        self.rows.append(dict(kind=kind, reserved_microsteps=maximum, actual_microsteps=None,
                              status='reserved'))
        self.save()
        return token

    def settle(self, token, actual, status):
        if type(token) is not int or not 0 <= token < len(self.rows):
            raise ValueError('Unknown physical reservation')
        if not isinstance(status, str) or not status or status == 'reserved':
            raise ValueError('Settlement requires a terminal work status')
        row = self.rows[token]
        if row['status'] != 'reserved':
            raise ValueError('Physical work cannot be settled twice')
        if actual is not None:
            if type(actual) is not int or not 0 <= actual <= row['reserved_microsteps']:
                raise ValueError('Provider exceeded its reserved physical budget')
            self.reserved -= row['reserved_microsteps']-actual
            self.actual += actual
        row.update(actual_microsteps=actual, status=status)
        self.save()

    def save(self):
        write(self.output, dict(schema='dex-offline-repair-budget-v1',
            limit_microsteps=self.limit, attributed_baseline_microsteps=self.baseline,
            new_known_microsteps=self.actual, new_charged_microsteps=self.reserved,
            unknown_cost_not_refunded=any(r['actual_microsteps'] is None for r in self.rows),
            model_calls=self.calls, limits=self.options, work=self.rows,
            wall_s=time.monotonic()-self.started,
            started_unix_s=self.started_unix_s,
            wall_deadline_granularity='Tool/model boundary and full planner window',
            original_baseline_model_and_preparation_costs='Retained in original case provenance'))
