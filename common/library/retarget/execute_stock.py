def run(context):
    # This procedure composes existing stage tools. It does not generate a new
    # search policy, set object poses, change physics or claim task success.
    count = context['upstream_solution']['control_frames']
    indices = sorted(set([0, count // 2, count - 1]))
    inspect_solution(indices)
    arguments = context.get('arguments', {})
    if 'grasp_refinement' in arguments:
        configure_retarget(grasp_refinement=arguments['grasp_refinement'],
            reason=arguments['reason'])
    result = optimize_solution(reason='Execute the complete inherited reference with the frozen stock search and articulated target hand.')
    if not result['physical_valid']:
        return {'state': 'working', 'physical_valid': False,
                'explanation': 'The full execution did not meet physical checks; retain it and diagnose using actual evidence.'}
    review = review_execution()
    return {'state': 'ready' if review['passed'] else 'working',
            'physical_valid': True, 'source_review_passed': review['passed'],
            'explanation': 'Full stock execution and independent source review completed; host checks determine delivery, GT object scoring remains independent.'}
