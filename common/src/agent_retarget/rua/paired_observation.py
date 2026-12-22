"""Compare one observable proposition using the same parts, basis and frame in both panes."""

TEXT_FIELDS = ('subject', 'reference', 'question', 'source_witness', 'native_witness')
BASES = ('image_plane', 'line_of_sight', 'oriented_surface', 'gravity',
         'object_frame', 'event_order', 'contact_load')
ANSWERS = ('yes', 'no', 'unknown')


def comparison_schema():
    fields = {key: dict(type='string', minLength=1) for key in TEXT_FIELDS}
    fields.update(basis=dict(enum=list(BASES)), source=dict(enum=list(ANSWERS)),
                  native=dict(enum=list(ANSWERS)))
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


def grip_appearance(reading):
    """A source/FK appearance difference can inform the trial without deciding object function."""
    kind = reading.get('comparison_role', 'operation_relation')
    if kind == 'operation_relation':
        return False
    if kind != 'grip_appearance' or reading.get('basis') not in ('image_plane', 'line_of_sight', 'oriented_surface'):
        raise ValueError('Use grip_appearance only for visible grasp form. Keep support, motion, '
                         'load, handoff, gross reversals and functional relations as operation_relation.')
    explanation = reading.get('object_effect_to_verify')
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError('Name the target object effect to verify in the actual replay for this grip observation.')
    return True


def comparison_outcome(reading):
    """Consistency of the reported observations; the reviewer owns their visual interpretation."""
    if not isinstance(reading, dict):
        raise ValueError('Read the existing pair. Record paired_reading with subject, reference, basis, '
                         'one yes/no question, source and native answers, source_witness and native_witness.')
    if any(not isinstance(reading.get(field), str) or not reading[field].strip() for field in TEXT_FIELDS):
        raise ValueError('Name both material regions, the question and the visible evidence or occluder in each pane.')
    if reading['subject'].strip().casefold() == reading['reference'].strip().casefold():
        raise ValueError('Specify the two distinct parts or landmarks whose relation you are observing.')
    if reading.get('basis') not in BASES or any(reading.get(k) not in ANSWERS for k in ('source', 'native')):
        raise ValueError(f'Use one comparison basis from {BASES}, with yes/no/unknown for each pane.')
    if 'unknown' in (reading['source'], reading['native']):
        return 'undetermined'
    return 'preserved' if reading['source'] == reading['native'] else 'violated'
