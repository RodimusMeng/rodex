"""Bounded views of retained public perception evidence, using session paging."""
from .history import allocations, project, reader
from .program import Tool


def _references(value):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key == 'history_ref':
                result['prior_perception_ref'] = dict(
                    record_index=child['round_index'], path=child['path'],
                    sha256=child['sha256'])
            elif key == 'note' and child == 'Full original value retained; use read_history to inspect a page.':
                result[key] = 'Full original value retained; use read_perception_history to inspect a page.'
            else:
                result[key] = _references(child)
        return result
    if isinstance(value, list):
        return [_references(child) for child in value]
    return value


class PerceptionHistory:
    """Only an already validated cache's public program history is accessible.

    No filesystem capability, source answer, private evaluation or new inference
    is exposed. Cache identity checks and original cost records stay unchanged.
    """
    def __init__(self, cache):
        self.records = cache['public_program_history']
        self._read = reader(self.records).function

    def overview(self):
        shares = allocations(self.records, 24000)
        return [dict(record_index=i, evidence=_references(project(row, i, budget=share)))
                for i, (row, share) in enumerate(zip(self.records, shares))]

    def read(self, record_index, path='', offset=0, limit=8):
        return _references(self._read(record_index, path, offset, limit))

    def tool(self):
        schema = dict(type='object', properties=dict(
            record_index=dict(type='integer', minimum=0), path=dict(type='string'),
            offset=dict(type='integer', minimum=0),
            limit=dict(type='integer', minimum=1, maximum=2048)),
            required=['record_index'], additionalProperties=False)
        return Tool('read_perception_history',
            'Read retained public programs and exact tool results from earlier host attempts of this same source. '
            'Use record_index and the JSON pointer in prior_perception_ref, then follow next_offset. '
            'Each page is bounded to 12000 bytes; original numeric subtrees remain readable. '
            'This does not rerun a provider, read private GT, or reset costs.',
            self.read, schema, dict(type='object'))
