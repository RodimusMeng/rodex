"""Keep construction work orders centered on demonstrated function."""

DETAIL_POLICY = 'function_before_submillimeter_detail'
DETAIL_GUIDANCE = (
    "Treat measured differences under 1 mm as observations, not mandatory edits or exact dimensions. "
    "When evidence shows a small feature affects the demonstrated function, describe the required "
    "motion, clearance or support and let the author choose the implementation."
)


def author_prompt(base, policy):
    if policy is None:
        return base
    if policy != DETAIL_POLICY:
        raise ValueError("Unknown construction detail policy")
    return base + "\n\n" + DETAIL_GUIDANCE
