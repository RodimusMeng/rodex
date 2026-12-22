"""Classify source media. Archived placements must still match their exact installed parent."""
from pathlib import Path
from .prelude_delivery import bind, read
from .program import ToolFeedbackError


def stock_origin(requirements, *, relation_id=None):
    """Read the explicitly named source containment relation or use an existing proxy default."""
    if not requirements:
        return None
    entity = requirements['entity']['id']
    if relation_id is not None:
        candidates = [row for row in requirements['scene_context']['relations']
                      if row['id'] == relation_id and row['kind'] == 'containment' and row['subject'] == entity]
        return candidates[0] if len(candidates) == 1 else None
    if requirements['entity']['disposition'] != 'proxy':
        return None
    member = requirements.get('scene_member') or {}
    if member.get('mode') not in ('moving_body', 'passive_body'):
        return None
    geometry = ' '.join(member.get('geometry', ())).lower().split()
    if not set(geometry) & {'bulk', 'granular', 'granules', 'particles', 'population', 'loose'}:
        return None
    candidates = [row for row in requirements['scene_context']['relations']
                  if row['kind'] == 'containment' and row['subject'] == entity
                  and row['requirement']['authority'] == 'observed'
                  and 0 in row['requirement']['frames']]
    return candidates[0] if len(candidates) == 1 else None



def require_stock_parent(population, scene):
    """Allow equivalent locations and binding order for this exact donor state."""
    scene = Path(scene)
    for field, name in [('parent_model', 'model.mjb'), ('parent_reset', 'INITIALIZATION.npz')]:
        if bind(scene/name)['sha256'] != population[field]['sha256']:
            raise ToolFeedbackError('Loose-stock placement must belong to the current donor model and reset.')
    old = read(population['parent_bindings'])
    new = read(bind(scene/'BINDINGS.json'))
    old_by_id = {row['object_id']: row for row in old}
    new_by_id = {row['object_id']: row for row in new}
    donor=population['donor_id']
    if len(old_by_id)!=len(old) or len(new_by_id)!=len(new) or donor not in old_by_id or donor not in new_by_id:
        raise ToolFeedbackError('Loose-stock placement must identify the same unique installed donor.')
    # The prepared tracked-object view may omit separate background binding
    # metadata. The full installed scene has identical model/reset bytes.
    # Compare the exact physical donor row, not unrelated catalogue coverage.
    a,b=old_by_id[donor],new_by_id[donor]
    if a.get('body_name')!=b.get('body_name') or a.get('body_id')!=b.get('body_id'):
        raise ToolFeedbackError('Loose-stock placement must use the same installed donor body.')

