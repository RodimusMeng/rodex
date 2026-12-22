def run(context):
    # Compute/select the recipe in the calling RUA program from the current
    # task, hand and geometry; the frozen skill applies the existing v2 core.
    # No stored world coordinates, source IDs or solved robot answers live here.
    arguments = context['arguments']
    return configure_retarget(
        grasp_refinement=arguments['grasp_refinement'],
        reason=arguments['reason'])
