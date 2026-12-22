"""Propose hand controls to recover an actual loaded grasp after an earlier revision.

Run with an installed V3 simulator environment. All paths in the request resolve relative to
the request file. The output is a version-bound candidate for the ordinary execution and review
entry points. The held object remains a freely simulated body throughout the search.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from agent_retarget.common import digest, dump
from agent_retarget.retarget.execution import integration_state, restore_integration_state
from agent_retarget.retarget.hand_model import inventory
from agent_retarget.rua.native_dynamics import verify_replay_pair


def read(path):
    return json.loads(path.read_text())


def archive(directory):
    version = verify_replay_pair(directory / "prepared", directory / "execution")
    states = directory / "execution" / "execution.npz"
    model = directory / "execution" / "model.mjb"
    return np.load(states, allow_pickle=False), {
        "reference_version": version,
        "replay_sha256": digest(states),
        "model_sha256": digest(model),
        "initialization_sha256": digest(directory / "prepared" / "INITIALIZATION.npz"),
    }


def bind_hand_and_object(model, directory, request):
    bindings = read(directory / "prepared" / "BINDINGS.json")
    matches = [row for row in bindings if row["object_id"] == request["object_id"]]
    if len(matches) != 1:
        raise ValueError("Choose one object_id from the current prepared BINDINGS.json.")
    body = model.body(matches[0]["body_name"]).id
    joint = matches[0]["joint_id"]
    if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Select a freely moving body whose held material is rigidly attached.")
    geom = model.geom(request["held_geometry"]).id
    if model.geom_bodyid[geom] != body:
        raise ValueError("The named held geometry belongs to another native body.")
    if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
        raise ValueError("Select a collision material on the object to measure hand load.")

    hand = inventory(model, request["hand_side"])
    actors = hand["actors"]
    materials = {part["geometry_id"]: actor for actor, value in actors.items() for part in value["surfaces"]}
    materials.update({g: "palm" for g in hand["palm_surfaces"]})
    allowed = {a["name"]: a["id"] for joint in hand["wrist_coordinates"] for a in joint["actuators"]}
    allowed.update({
        a["name"]: a["id"]
        for actor in actors.values() for joint in actor["joints"] for a in joint["actuators"]
    })
    modes = request["actuator_modes"]
    if not modes or any(not row for row in modes):
        raise ValueError("Give each coordinated control mode a mapping of native actuator names to signed increments.")
    basis = np.zeros((len(modes), model.nu))
    for i, row in enumerate(modes):
        for name, increment in row.items():
            drive = allowed.get(name)
            if drive is None:
                raise ValueError(f"{name} is outside the bound {hand['side']} native hand inventory.")
            if not np.isclose(model.actuator_biasprm[drive, 1], -model.actuator_gainprm[drive, 0]) or model.actuator_gainprm[drive, 0] <= 0:
                raise ValueError(f"{name} needs a positive-gain native position control channel.")
            basis[i, drive] = float(increment)
    if not np.isfinite(basis).all() or np.linalg.matrix_rank(basis) != len(basis):
        raise ValueError("Use finite, linearly independent actuator modes for this material correction.")
    return hand, body, model.jnt_dofadr[joint], geom, materials, basis


def hand_load(model, state, surface, materials, actors, up):
    normal = np.zeros(len(actors))
    vertical = 0.0
    wrench = np.zeros(6)
    for index, contact in enumerate(state.contact):
        if contact.efc_address < 0 or surface not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == surface else contact.geom1
        if other not in materials:
            continue
        mj.mj_contactForce(model, state, index, wrench)
        normal[actors.index(materials[other])] += max(0.0, wrench[0])
        direction = 1 if contact.geom2 == surface else -1
        vertical += direction * (contact.frame.reshape(3, 3).T @ wrench[:3]) @ up
    return normal, float(vertical)


def recover(request_path, output):
    request = read(request_path)
    root = request_path.parent
    current_dir = root / request["current_replay"]
    anchor_dir = root / request["loaded_replay"]
    current, current_binding = archive(current_dir)
    anchor, anchor_binding = archive(anchor_dir)
    if current_binding["model_sha256"] != anchor_binding["model_sha256"]:
        raise ValueError("Rebind both archives to the same compiled physical model and independently replay.")
    for key, binding in (("current_replay_sha256", current_binding), ("loaded_replay_sha256", anchor_binding)):
        if request[key] != binding["replay_sha256"]:
            raise ValueError(f"Refresh {key} from the actual independently replayed command archive.")
    model = mj.MjModel.from_binary_path(str(current_dir / "execution" / "model.mjb"))
    hand, body, dof, surface, materials, basis = bind_hand_and_object(model, current_dir, request)
    palm = hand["palm_body"]
    actors = list(hand["actors"]) + ["palm"]
    actor_geoms = [[g for g, role in materials.items() if role == actor] for actor in actors]
    up = -np.asarray(model.opt.gravity)
    up = up / np.linalg.norm(up) if np.linalg.norm(up) else np.zeros(3)
    clock, ticks, controls = (current[k] for k in ("reference_source_time_s", "ticks", "ctrl"))
    np.testing.assert_array_equal(clock, anchor["reference_source_time_s"])
    np.testing.assert_array_equal(ticks, anchor["ticks"])
    start_time, end_time = map(float, request["source_interval_s"])
    start = int(np.searchsorted(clock, start_time, side="right"))
    stop = int(np.searchsorted(clock, end_time, side="right"))
    if not 0 <= start_time < end_time <= clock[-1] + 1e-8 or stop <= start:
        raise ValueError("Select a nonempty source-clock interval inside both replay archives.")
    stride_s = float(request.get("advance_s", 0.05))
    horizon_s = float(request.get("horizon_s", 0.12))
    if stride_s <= 0 or horizon_s < stride_s:
        raise ValueError("A short forecast must cover the entire issued action interval.")
    cap = request.get("soft_total_normal_force_n")
    if cap is not None and (not np.isfinite(cap) or cap <= 0):
        raise ValueError("Choose a positive, physically motivated soft force target or omit the force target.")
    # These scales express errors in units of the user's chosen material tolerances.
    position_scale = float(request.get("position_scale_m", 0.013))
    material_scale = float(request.get("material_scale_m", 0.007))
    angular_scale = float(request.get("orientation_scale_rad", 0.22))
    gap_scale = float(request.get("surface_gap_scale_m", 0.006))
    if min(position_scale, material_scale, angular_scale, gap_scale) <= 0:
        raise ValueError("Geometric error scales must be positive and expressed in meters or radians.")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "CONTROL.npz").exists():
        raise FileExistsError("Choose a new output directory for the revised command stream.")

    def observe(state, fk):
        fk.qpos[:] = state.qpos
        mj.mj_fwdPosition(model, fk)
        pos = fk.xpos[body].copy()
        rotation = fk.xmat[body].reshape(3, 3).copy()
        palm_pos = fk.xpos[palm].copy()
        palm_rotation = fk.xmat[palm].reshape(3, 3)
        gaps = np.array([
            min((mj.mj_geomDistance(model, fk, surface, g, 0.055, None) for g in geoms), default=0.055)
            for geoms in actor_geoms
        ])
        return (pos, rotation, palm_pos, rotation.T @ (palm_pos - pos), rotation.T @ palm_rotation,
                gaps, state.qvel[dof:dof + 6].copy())

    def difference(measured, reference):
        p, r, h, hp, hr, g, v = measured
        target, tr, th, thp, thr, tg, tv = reference
        rot_error = Rotation.from_matrix(r @ tr.T).as_rotvec()
        grasp_rot_error = Rotation.from_matrix(hr @ thr.T).as_rotvec()
        return np.r_[(p - target) / position_scale, rot_error / angular_scale,
                     (hp - thp) / material_scale, grasp_rot_error / (1.2 * angular_scale),
                     (h - th) / (2.7 * position_scale), (np.minimum(g, .025) - np.minimum(tg, .025)) / gap_scale,
                     (v[:3] - tv[:3]) / .33, (v[3:] - tv[3:]) / 2.2]

    # Replay the loaded controls and validate each actual boundary before using their contacts as targets.
    reference = restore_integration_state(model, anchor["initial_integration_state"])
    fk = mj.MjData(model)
    goal_poses, goal_loads = [], []
    for index in range(stop):
        reference.ctrl[:] = anchor["ctrl"][index]
        mj.mj_step(model, reference, nstep=int(ticks[index]))
        np.testing.assert_allclose(reference.qpos, anchor["qpos"][index], rtol=0, atol=1e-9)
        goal_poses.append(observe(reference, fk))
        goal_loads.append(hand_load(model, reference, surface, materials, actors, up))
    if not any(load.sum() > .05 for load, _ in goal_loads[start:stop]):
        raise ValueError("The selected material has no measured hand load in the reference interval. Inspect body, side, material and source phase.")
    state = restore_integration_state(model, current["initial_integration_state"])
    for index in range(start):
        state.ctrl[:] = controls[index]
        mj.mj_step(model, state, nstep=int(ticks[index]))
    if start:
        np.testing.assert_allclose(state.qpos, current["qpos"][start - 1], rtol=0, atol=1e-9)

    proposed = controls.copy()
    rows = []
    penetration_limit = request.get("soft_penetration_m")
    if penetration_limit is not None and (not np.isfinite(penetration_limit) or penetration_limit < 0):
        raise ValueError("Use a nonnegative soft penetration target justified by the scene and its contact solver.")
    mode_count = len(basis)
    prior = np.zeros(mode_count)
    limit = float(request.get("mode_bound", 6.0))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("mode_bound must be a finite, positive multiple of the supplied actuator modes.")
    lower = np.where(model.actuator_ctrllimited, model.actuator_ctrlrange[:, 0], -np.inf)
    upper = np.where(model.actuator_ctrllimited, model.actuator_ctrlrange[:, 1], np.inf)
    permitted = np.any(basis != 0., axis=0)
    k = start
    with ThreadPoolExecutor(max_workers=int(request.get("workers", 4))) as pool:
        while k < stop:
            source_start = clock[k - 1] if k else 0.
            advance = min(stop, max(k + 1, int(np.searchsorted(clock, source_start + stride_s + 1e-7, side="right"))))
            end = min(stop, max(advance, int(np.searchsorted(clock, source_start + horizon_s + 1e-7, side="right"))))
            sample = {advance - 1, k + (end - k) // 2, end - 1}
            warm = np.clip((clock[k:end] - source_start) / min(.035, stride_s), 0., 1.)
            warm = warm * warm * (3. - 2. * warm)
            prefix = integration_state(model, state)

            def evaluate(params, with_commands=False):
                actual = restore_integration_state(model, prefix)
                local_fk = mj.MjData(model)
                weights = prior + warm[:, None] * (params - prior)
                commands = controls[k:end].copy()
                commands[:, permitted] = np.clip(commands[:, permitted] + (weights @ basis)[:, permitted],
                                                 lower[permitted], upper[permitted])
                terms = []
                peak_penetration = 0.
                for offset, command in enumerate(commands):
                    index = k + offset
                    actual.ctrl[:] = command
                    mj.mj_step(model, actual, nstep=int(ticks[index]))
                    if penetration_limit is not None:
                        peak_penetration = max(peak_penetration, float(-np.min(actual.contact.dist, initial=0.)))
                    if index not in sample:
                        continue
                    weight = 1. if index == end - 1 else .65
                    terms.extend(weight * difference(observe(actual, local_fk), goal_poses[index]))
                    if cap is not None:
                        measured, lift = hand_load(model, actual, surface, materials, actors, up)
                        desired, desired_lift = goal_loads[index]
                        desired = desired * min(1., cap / max(desired.sum(), .1))
                        terms.extend(weight * .36 * (np.log1p(measured / .3) - np.log1p(desired / .3)))
                        terms.extend((weight * np.clip((lift - desired_lift) / 4., -3., 3.),
                                      weight * max(0., measured.sum() - cap) / 20.))
                if penetration_limit is not None:
                    terms.append(max(0., peak_penetration - penetration_limit) / material_scale)
                terms = np.r_[terms, .30 * params, .45 * (params - prior)]
                return (terms, commands) if with_commands else terms

            best = min((prior.copy(), prior * .72, np.zeros_like(prior)), key=lambda v: np.linalg.norm(evaluate(v)))
            residual = evaluate(best)
            initial_loss = np.linalg.norm(residual)
            for radius in (.4, .22):
                directions = radius * np.eye(mode_count)
                grad = np.array(list(pool.map(lambda v: (evaluate(best + v) - evaluate(best - v)) / (2 * radius), directions))).T
                weight = 1. / np.sqrt(np.maximum(1., np.abs(residual) / 2.9))
                step_bound = np.minimum(2., limit)
                lo, hi = np.maximum(-step_bound, -limit - best), np.minimum(step_bound, limit - best)
                if np.any(hi <= lo):
                    break
                correction = lsq_linear(np.vstack((grad * weight[:, None], .22 * np.eye(mode_count))),
                                        np.r_[-residual * weight, np.zeros(mode_count)], bounds=(lo, hi)).x
                choices = [np.clip(best + alpha * correction, -limit, limit) for alpha in (1., .65, .30)]
                tested = list(pool.map(evaluate, choices))
                index = int(np.argmin([np.linalg.norm(value) for value in tested]))
                if np.linalg.norm(tested[index]) >= np.linalg.norm(residual):
                    break
                best, residual = choices[index], tested[index]
            revised, commands = evaluate(best, with_commands=True)
            for offset in range(advance - k):
                proposed[k + offset] = commands[offset]
                state.ctrl[:] = commands[offset]
                mj.mj_step(model, state, nstep=int(ticks[k + offset]))
            prior = prior + warm[advance - k - 1] * (best - prior)
            observation = observe(state, fk)
            goal = goal_poses[advance - 1]
            force, lift = hand_load(model, state, surface, materials, actors, up)
            rows.append(dict(source_time_s=float(clock[advance - 1]), initial_loss=float(initial_loss),
                             revised_loss=float(np.linalg.norm(revised)),
                             object_displacement_m=float(np.linalg.norm(observation[0] - goal[0])),
                             object_rotation_rad=float(Rotation.from_matrix(observation[1] @ goal[1].T).magnitude()),
                             hand_normal_load_n=dict(zip(actors, force.tolist())), hand_upward_load_n=lift))
            k = advance

    np.testing.assert_array_equal(proposed[:start], controls[:start])
    np.testing.assert_array_equal(proposed[stop:], controls[stop:])
    np.testing.assert_array_equal(proposed[:, ~permitted], controls[:, ~permitted])
    np.savez_compressed(output / "CONTROL.npz", ctrl=proposed, clock=clock)
    dump(output / "MATERIAL_RECOVERY.json", dict(
        request_sha256=digest(request_path), current=current_binding, loaded=anchor_binding,
        object_id=request["object_id"], geometry=request["held_geometry"], family=hand["family"],
        side=hand["side"], actors=actors, interval=[start_time, end_time],
        output_sha256=digest(output / "CONTROL.npz"), measurements=rows,
        scope="Candidate hand setpoints. Independently execute the complete current episode and check source semantics and contact at the intervening microsteps.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recover(args.request.resolve(), args.output.resolve())
