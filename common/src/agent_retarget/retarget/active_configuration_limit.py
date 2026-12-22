"""Configuration bounds for the actor this robot-only IK can actually move.

Given frozen-actor state is an input, not another IK variable. Its residuals
remain visible to whole-reference evaluation. Collision and equality limits
are separate and must not be filtered by this helper.
"""
import numpy as np


def active_configuration_limit(model, active_dofs):
    import mink
    active = np.asarray(active_dofs, dtype=int)
    if (active.ndim != 1 or not len(active) or len(set(active)) != len(active)
            or np.any(active < 0) or np.any(active >= model.nv)):
        raise ValueError("Actual unique movable native DOFs required")

    class ActiveConfigurationLimit(mink.ConfigurationLimit):
        def compute_qp_inequalities(self, configuration, dt):
            original = super().compute_qp_inequalities(configuration, dt)
            if original.G is None:
                return original
            G = original.G.toarray() if hasattr(original.G, "toarray") else np.asarray(original.G)
            selected = np.any(G[:, active] != 0, axis=1)
            return mink.Constraint(G=G[selected], h=original.h[selected])

    return ActiveConfigurationLimit(model)
