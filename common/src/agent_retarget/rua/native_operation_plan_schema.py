"""The public static contract for native operation planning."""


def control_edit_schema():
    number = dict(type='number')
    waypoint = dict(type='array', items=number, minItems=2, maxItems=2)
    return dict(type='object', required=['channel','name','delta_waypoints'], properties=dict(
        channel=dict(enum=['position','command']), name=dict(type='string',minLength=1),
        delta_waypoints=dict(type='array',items=waypoint,minItems=2),
        sampled_command_targets=dict(type='array',items=number)))


def plan_schema(fields, focus_fields=None):
    text = dict(type='string', minLength=1)
    identifier = dict(type='string', pattern='^[0-9a-f]{64}$')
    hand = dict(type='string', enum=['left', 'right'])
    number = dict(type='number')

    def obj(required, **properties):
        return dict(type='object', properties=properties, required=required)

    def array(items, minimum=None):
        return dict(type='array', items=items, **({'minItems': minimum} if minimum else {}))

    check = obj(['field', 'basis'], field=dict(type='string', enum=list(fields)), basis=text,
                min=dict(type=['number', 'null']), max=dict(type=['number', 'null']))
    finding = obj(['basis', 'job', 'path', 'sha256', 'finding', 'informs'],
                  basis=dict(type='string', enum=['reference', 'parent_replay']), job=text, path=text,
                  sha256=identifier, finding=text, informs=text, physical_measurement=obj(['path'],path=array(dict(type=['string','integer']))))
    terminal = obj(['expect', 'basis_kind', 'basis'], expect=dict(enum=['loaded', 'released']),
                   basis_kind=dict(enum=['physical_objective', 'source_observation']), basis=text,
                   object_geometries=array(text), material_groups=array(array(text, 1)), continuous=dict(type='boolean'))
    grasp = obj(['hand', 'entity_id', 'hand_geometries', 'check'], hand=hand, entity_id=text,
                hand_geometries=array(text, 1), check=text, instance_ids=array(text), terminal_load=terminal)
    region = obj(['geom', 'center_geom_m', 'radius_m'], geom=text,
                 center_geom_m=dict(type='array', items=number, minItems=3, maxItems=3),
                 radius_m=dict(type='number', exclusiveMinimum=0))
    relation = obj(['phase_id', 'relation', 'geoms', 'basis'], phase_id=text,
                   relation=dict(enum=['intended', 'support', 'avoid']), basis=text, region=region,
                   geoms=dict(type='array', items=text, minItems=2, maxItems=2, uniqueItems=True))
    from .object_revision import MEASURES,REDUCTIONS
    vec=dict(type='array',items=number,minItems=3,maxItems=3)
    bounds=dict(type='array',items=number,minItems=2,maxItems=2)
    local_check=obj(['phase_id','window_s','measure','axis','reduce','basis'],phase_id=text,window_s=bounds,
        source_check_id=text, assertion=dict(enum=['observation','inside_opening','sustained_support']),
        measure=dict(enum=list(MEASURES)),reduce=dict(enum=list(REDUCTIONS)),basis=text,min=number,max=number,
        axis=vec,object_axis=vec,object_point_m=vec,reference_point_m=vec,reference_object_id=text,functional_joint=text)
    phase = obj(['phase_id', 'object_id', 'side', 'critical_time_s', 'source_relation',
                 'rgb_handles', 'prediction', 'checks'],
                phase_id=text, object_id=text, reference_object_id=text, component_joint=text, side=hand, critical_time_s=number, source_relation=text,
                rgb_handles=array(text, 1), prediction=text, checks=array(check, 1),
                source_checks=dict(anyOf=[
                    array(obj(['id','measurement','expected'],id=text,measurement=text,expected=text)),
                    dict(type='object', additionalProperties=dict(anyOf=[
                        text, obj(['measurement','expected'],measurement=text,expected=text)]))]),
                calculation_ids=array(text), other_sides=array(hand), other_active_objects=array(text),
                workbench_evidence=array(finding), grasp_checks=array(grasp),
                object_response_decision=obj(['failure_window_s','diagnosis','control_hypothesis','expected_object_response',
                                              'verification_window_s'],
                    failure_window_s=dict(type='array',items=number,minItems=2,maxItems=2),
                    diagnosis=text,control_hypothesis=text,expected_object_response=text,
                    verification_window_s=dict(type='array',items=number,minItems=2,maxItems=2),
                    load_scenario=text,reference_object_id=text,functional_joint=text,
                    analysis_object_id=dict(type='string', minLength=1,
                        description='Reviewed compiled object whose physical evidence governs this change, when different from phase object_id.'),
                    local_checks=array(local_check,1)))
    edit = control_edit_schema()
    phase['properties']['object_response_decision']['description'] = (
        'Only the listed decision fields. A signed measurement belongs at workbench_evidence[].physical_measurement.path in this phase.')
    return obj(['parent_version', 'reason', 'phases'], parent_version=identifier, reason=text,
               phases=array(phase, 1), revision_scope=dict(enum=['object_action','geometry_diagnostic']), edits=array(edit), contact_relations=array(relation),
               case_edit_artifact=obj(['job', 'path', 'sha256'], job=text, path=text, sha256=identifier),
               focus=obj(['phase_id', 'field'], phase_id=text, field=dict(type='string',description='Choose one of current_operation_trial.focus_options, already present in phase checks.')),
               responds_to=obj(['trial_id', 'decision'], trial_id=identifier, decision=text))


def static_issues(errors, limit=12):
    """Keep path/contract and aggregate the input's independent validation errors."""
    findings = {}
    for error in errors:
        path = 'arguments' + ''.join(f'[{part}]' if type(part) is int else '.' + part
                                     for part in error.absolute_path)
        if error.validator == 'required':
            detail = 'missing ' + ', '.join(sorted(set(error.validator_value) - error.instance.keys()))
        elif error.validator == 'additionalProperties' and isinstance(error.instance, dict) and 'properties' in error.schema and not error.schema.get('patternProperties'):
            fields = error.schema['properties']
            detail = 'unexpected ' + ', '.join(sorted(error.instance.keys() - fields.keys()))
            detail += '; allowed ' + ', '.join(fields)
        elif error.validator == 'enum':
            detail = 'choose one of ' + ', '.join(error.validator_value)
        elif error.validator in ('type', 'pattern', 'minItems', 'minLength'):
            detail = f'{error.validator} expects {error.validator_value}'
        else:
            detail = f'failed {error.validator}'
        findings[path, detail] = None
    result = [f'{path}: {detail}' for path, detail in list(findings)[:limit]]
    if len(findings) > limit:
        result.append(f'{len(findings) - limit} additional static schema issues')
    return result
