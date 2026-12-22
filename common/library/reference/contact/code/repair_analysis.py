"""Public, evidence-bound repair decisions; no private reasoning or task presets."""
import hashlib
import json
import math


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate(analysis, *, reference_version, source_plan, evidence, received_images, joint_names):
    """Check provenance and executability, not whether the scientific conclusion is true.

    A missing factor can be explicitly unknown or irrelevant with a reason. Do not
    invent force, friction or invisible anatomy to satisfy a complete-looking form.
    """
    if analysis.get('reference_version') != reference_version:
        raise ValueError('Analysis belongs to another reference; inspect current evidence')
    if analysis.get('source_plan_sha256') != source_plan['contract_sha256']:
        raise ValueError('Analysis must preserve the authoritative source relationship plan')
    for name in ('observed_failure', 'causal_hypothesis', 'source_topology_preserved',
                 'alternatives_considered', 'why_this_action', 'side_effects_and_recheck'):
        if not isinstance(analysis.get(name), str) or not analysis[name].strip():
            raise ValueError('Missing public decision basis: '+name)
    citations = analysis.get('image_handles', [])
    if not citations or any(h not in received_images for h in citations):
        raise ValueError('Cite successfully received current images, then assess their visibility')
    factors = analysis.get('physical_factors', {})
    required = ('mass_com_gravity', 'contact_normals_and_actor_roles', 'friction_and_material',
                'force_and_moment_balance', 'relative_motion_and_inertia', 'environment_support')
    for name in required:
        row = factors.get(name, {})
        if row.get('status') not in ('measured', 'calculated', 'hypothesis', 'unknown', 'not_relevant') or not row.get('basis'):
            raise ValueError('Explain measured/assumed/unknown applicability: '+name)
    measures = analysis.get('measurements', [])
    if not measures:
        raise ValueError('Bind the diagnosis to actual current physics measurements')
    from repair_witness import numeric_leaves
    known = numeric_leaves(evidence)
    for row in measures:
        path = row['path']; value = row['value']
        if path not in known or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Unknown or nonfinite measurement: '+path)
        if not math.isclose(value, known[path], rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError('Measurement does not match current replay: '+path)
    action = analysis.get('action', {})
    if action.get('tool') not in ('apply_native_region_grasp', 'apply_native_joint_trajectory'):
        raise ValueError('Choose the real executable mutation tool, or obtain missing owner evidence first')
    dofs = action.get('allowed_joints', [])
    if not dofs or len(set(dofs)) != len(dofs) or set(dofs)-set(joint_names):
        raise ValueError('Name actual unique native DOFs')
    checks = analysis.get('effect_checks', [])
    if not checks:
        raise ValueError('State at least one measurable expected effect on the observed failure')
    for check in checks:
        event = check['event']; metric = check['metric']
        if event not in evidence['events'] or metric not in numeric_leaves(evidence['events'][event]):
            raise ValueError('Expected effect needs a current same-event measurement')
        if check['direction'] not in ('increase', 'decrease', 'preserve'):
            raise ValueError('Unknown effect direction')
        if not math.isfinite(float(check.get('minimum_change', 0))) or float(check.get('minimum_change', 0)) < 0:
            raise ValueError('Effect tolerance must be nonnegative and finite')
    return dict(schema='dex-evidence-bound-public-repair-analysis-v1', analysis_sha256=identity(analysis),
                reference_version=reference_version, evidence_sha256=identity(evidence),
                source_plan_sha256=source_plan['contract_sha256'], allowed_joints=dofs,
                effect_checks=checks, scientific_conclusion_verified=False,
                note='Provenance and executable action checked. Full replay and new pixel review decide the effect.')


def bind_mutation(specification, analysis, receipt, current_version):
    if receipt['analysis_sha256'] != identity(analysis) or receipt['reference_version'] != current_version:
        raise ValueError('Repair analysis changed or belongs to an old reference')
    if set(specification['allowed_joints']) != set(receipt['allowed_joints']):
        raise ValueError('Executed DOFs differ from the justified action; revise the analysis explicitly')
    expected_tool = 'apply_native_joint_trajectory' if 'waypoints' in specification else 'apply_native_region_grasp'
    if analysis['action']['tool'] != expected_tool:
        raise ValueError('Mutation type differs from the justified action')
    return dict(specification, effect_checks=receipt['effect_checks'], repair_analysis_sha256=receipt['analysis_sha256'])
