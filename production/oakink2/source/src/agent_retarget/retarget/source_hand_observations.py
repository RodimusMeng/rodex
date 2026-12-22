"""Bound source-image hand witnesses for an already registered native replay view."""
import json
from pathlib import Path

import numpy as np

from agent_retarget.common import digest, dump


def _read(path):
    with Path(path).open() as file:
        return json.load(file)


def _fisheye624(rays, parameters):
    """Project optical rays with the Aria six radial, two tangential and four prism terms."""
    rays = np.atleast_2d(np.asarray(rays, dtype=float))
    params = np.asarray(parameters, dtype=float)
    if rays.shape[1] != 2 or params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0:
        raise ValueError("Invalid FISHEYE624 intrinsics or rays")
    radius = np.linalg.norm(rays, axis=1)
    angles = np.arctan(radius)
    polynomial = np.polynomial.polynomial.polyval(angles ** 2, np.r_[1., params[3:9]])
    distorted = rays * (angles * polynomial / np.maximum(radius, 1e-14))[:, None]
    rr = np.sum(distorted ** 2, axis=1)
    tangent = params[9:11]
    shift = 2 * (distorted @ tangent)[:, None] * distorted + rr[:, None] * tangent
    prism = np.column_stack((rr, rr ** 2)) @ params[11:].reshape(2, 2).T
    return params[1:3] + params[0] * (distorted + shift + prism)


def rectified_hand_pixels(points, optics, target_k):
    """Invert calibrated source pixels. Points outside the measured optical field stay unknown."""
    from scipy.optimize import least_squares

    points = np.asarray(points, dtype=float)
    if points.shape != (21, 2):
        raise ValueError("Expected one complete 21-point source hand observation")
    if not str(optics.get("projection_model_type", "")).endswith("FISHEYE624"):
        raise ValueError("No supported source pixel transform for this lens")
    params = np.asarray(optics["projection_params"], dtype=float)
    xy_scale = np.array([target_k["fx"], target_k["fy"]])
    offset = np.array([target_k["cx"], target_k["cy"]])
    output = []
    for point in points:
        if not np.isfinite(point).all() or np.any(point < 0) or np.any(point >= [optics["image_width"], optics["image_height"]]):
            output.append(None)
            continue
        ray = least_squares(lambda x: _fisheye624(x, params)[0] - point,
                            (point - params[1:3]) / params[0]).x
        angle = float(np.arctan(np.linalg.norm(ray)))
        residual = np.linalg.norm(_fisheye624(ray, params)[0] - point)
        output.append((offset + xy_scale * ray).tolist()
                      if angle <= float(optics["max_solid_angle"]) and residual < .05 else None)
    return output


def projected_hand_shape(points):
    """Compare visible topology in one image, independent of hand size, image scale or in-plane rotation."""
    if len(points) != 21:
        raise ValueError("Use the wrist and four canonical landmarks for each of the five fingers")
    xy = np.array([p if p is not None else [np.nan, np.nan] for p in points], dtype=float)
    if xy.shape != (21, 2):
        raise ValueError("Expected 21 projected image point pairs")
    index, little = xy[[5, 17]] - xy[0]
    area_scale = np.linalg.norm(index) * np.linalg.norm(little)
    palm = float(np.linalg.det(np.stack([index, little])) / area_scale) if area_scale > 1.e-12 else None
    fingers = {}
    for i, name in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        chain = xy[1 + 4 * i:5 + 4 * i]
        length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
        fingers[name] = float(np.linalg.norm(chain[-1] - chain[0]) / length) if length > 1.e-12 else None
    return dict(signed_wrist_index_little_image_area=palm, projected_finger_straightness=fingers)


def spatial_hand_shape(joints):
    """Measure an anatomical basis and finger reach with the same 21-site convention on either hand."""
    points = np.asarray(joints, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return None
    knuckles = points[[5, 9, 13, 17]]
    forward = knuckles.mean(axis=0) - points[0]
    radial = knuckles[0] - knuckles[-1]
    scale = np.linalg.norm(radial)
    if scale < 1.e-8 or np.linalg.norm(forward) < scale * .1:
        return None
    forward /= np.linalg.norm(forward)
    radial -= forward * (radial @ forward)
    if np.linalg.norm(radial) < .1 * scale:
        return None
    radial /= np.linalg.norm(radial)
    axes = np.column_stack((radial, forward, np.cross(radial, forward)))
    fingers = points[1:].reshape(5, 4, 3)
    lengths = np.linalg.norm(np.diff(fingers, axis=1), axis=2).sum(axis=1)
    if np.any(lengths < scale * .05):
        return None
    reach = ((fingers[:, 1:] - fingers[:, :1]) @ axes) / lengths[:, None, None]
    return dict(radial_forward_cross_columns=axes.tolist(),
                finger_reach_in_palm={name: row.tolist() for name, row in
                                      zip(("thumb", "index", "middle", "ring", "pinky"), reach)})


def compare_finger_folding(source_pixels, actual_pixels, source_shape, actual_shape):
    """Compare tip-to-base chord divided by chain length in the image and in 3D."""
    source = projected_hand_shape(source_pixels)["projected_finger_straightness"]
    actual = projected_hand_shape(actual_pixels)["projected_finger_straightness"]
    # The last normalized reach vector joins each finger base to its tip.
    # Taking its norm also works on previous source receipts without adding fields.
    def spatial_ratio(shape, digit):
        if shape is None:
            return None
        return float(np.linalg.norm(shape["finger_reach_in_palm"][digit][-1]))

    return {digit: dict(source_projected=source[digit], actual_projected=actual[digit],
                        source_estimated_spatial=spatial_ratio(source_shape, digit),
                        actual_spatial=spatial_ratio(actual_shape, digit)) for digit in source}


def register_estimated_hand_shape(joints, rectified_uv, intrinsics):
    """Place a metric hand estimate in the rectified optical frame using its bound 2D evidence."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    xyz = np.asarray(joints, dtype=float)
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all() or spatial_hand_shape(xyz) is None:
        return dict(status="missing_or_degenerate_hand_shape")
    pixels = np.asarray([p if p is not None else [np.nan, np.nan] for p in rectified_uv], dtype=float)
    valid = np.isfinite(pixels).all(axis=1)
    if valid.sum() < 7 or valid[[0, 5, 9, 13, 17]].sum() < 3:
        return dict(status="insufficient_registered_palm_points", valid_keypoints=int(valid.sum()))
    target = pixels[valid]
    extent = np.linalg.norm(np.ptp(target, axis=0))
    spreads = np.linalg.svd(target - target.mean(0), compute_uv=False)
    if extent < 8. or spreads[1] < .03 * spreads[0]:
        return dict(status="image_landmarks_do_not_resolve_palm_plane", span_px=float(extent))
    focal = np.array([intrinsics["fx"], intrinsics["fy"]], dtype=float)
    center = np.array([intrinsics["cx"], intrinsics["cy"]], dtype=float)
    if not np.isfinite(np.r_[focal, center]).all() or np.any(focal <= 0):
        raise ValueError("Use finite positive rectified intrinsics")
    local = xyz - xyz[0]
    # A positive wrist depth and projection of every measured point constrain the fit.
    # Image-only scale and the depth of an occluded finger remain inherited from the estimator.
    depth = max(float(xyz[0, 2]), float(np.max(np.linalg.norm(local, axis=1))), .01)
    wrist_px = pixels[0] if valid[0] else target.mean(0)
    initial = np.r_[np.zeros(3), (wrist_px - center) * depth / focal, depth]

    def positions(parameters):
        return Rotation.from_rotvec(parameters[:3]).apply(local) + parameters[3:]

    def residual(parameters):
        points = positions(parameters)[valid]
        uv = center + focal * points[:, :2] / np.maximum(points[:, 2:], 1.e-5)
        return (uv - target).ravel()

    fit = least_squares(residual, initial, loss="soft_l1", f_scale=max(1., .012 * extent), max_nfev=120)
    aligned = positions(fit.x)
    errors = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
    median = float(np.median(errors))
    report = dict(valid_keypoints=int(valid.sum()), used_indices=np.flatnonzero(valid).tolist(),
                  median_reprojection_px=median, p90_reprojection_px=float(np.quantile(errors, .9)),
                  span_px=float(extent))
    if not fit.success or (aligned[:, 2] <= 0).any() or median > .06 * extent:
        return dict(status="poor_rectified_agreement", **report)
    return dict(status="registered_estimate", **report,
                raw_estimate_to_rectified_rotation_deg=float(np.degrees(np.linalg.norm(fit.x[:3]))),
                shape=spatial_hand_shape(aligned))


def _estimator_input(source, hand_file, hand_record):
    signature = hand_record["input_manifest_sha256"]
    bound = source.get("input_sha256", {})
    candidates = [Path(k) for k, v in bound.items() if v == signature]
    candidates.append(Path(source["source_manifest"]))
    reuse = hand_file.parent / "CACHE_REUSE.json"
    if reuse.is_file():
        provenance = _read(reuse)
        authority = provenance.get("files", {}).get(hand_file.name, {})
        if (not provenance.get("gt_or_evaluation_copied") and authority.get("sha256") == bound.get(str(hand_file))
                and provenance.get("source_manifest_sha256") == signature):
            candidates.append(Path(provenance["source_manifest"]))
    for path in candidates:
        if path.is_file() and digest(path) == signature:
            return path
    raise ValueError("The original hand estimator's RGB input manifest is unavailable")


def bind_registered_hand_observations(candidate, manifest, projection_file, indices):
    """Publish only source detections whose side, clock, raw pixels, calibration and replay are attributable."""
    from .stage_source import receipt

    _, source = receipt(candidate / "inputs")
    hand_file = Path(source.get("hand_reference") or "")
    if not hand_file.is_file():
        return None
    hand_sha = source.get("input_sha256", {}).get(str(hand_file))
    if not hand_sha or digest(hand_file) != hand_sha:
        raise ValueError("Hand estimate was not bound by the compiled input bundle")
    hands = _read(hand_file)
    if (hands.get("truth_boxes_used") or hands.get("mano_or_mocap_truth_loaded") or hands.get("object_truth_loaded")
            or hands.get("source") != "estimated"):
        return None
    original = _read(manifest)
    if original.get("sequence_id") != hands.get("sequence_id"):
        raise ValueError("Hand detector and original RGB represent different sequences")
    provider_path = _estimator_input(source, hand_file, hands)
    provider = _read(provider_path)
    p = _read(projection_file)
    camera = source["camera_trajectory"]
    if digest(camera["receipt"]) != p["binding"]["camera_receipt_sha256"]:
        raise ValueError("The registered source camera differs from the sensor receipt")
    if digest(candidate / "execution/execution.npz") != p["binding"]["replay_sha256"]:
        raise ValueError("Registered hand observations require the same execution archive")
    if digest(candidate / "execution/model.mjb") != p["binding"]["model_sha256"]:
        raise ValueError("Registered hand observations require the same compiled model")
    camera_record = _read(camera["receipt"])
    rect_manifest = Path(camera_record["rectified_manifest"])
    rectification = rect_manifest.parent / "RECTIFICATION.json"
    if not rectification.is_file():
        return None
    calibration = _read(rectification)
    optics_file = rect_manifest.parent.parent / "RGB_INTRINSICS.json"
    if not optics_file.is_file() or digest(optics_file) != calibration.get("optics_sha256"):
        raise ValueError("The rectified view has no matching original lens calibration")
    optics = _read(optics_file)
    if not str(optics.get("projection_model_type", "")).endswith("FISHEYE624"):
        return None
    allowed = set(source["active_hands"])
    output = projection_file.parent / "REGISTERED_HAND_OBSERVATIONS.json"
    binding = dict(**p["binding"], hand_reference_sha256=hand_sha, optics_sha256=digest(optics_file),
                   original_manifest_sha256=digest(manifest), estimator_manifest_sha256=digest(provider_path))
    result = _read(output) if output.is_file() else dict(
        binding=binding, frame_size_px=p["source_size_px"], frames={},
        evidence="Existing estimated 2-D keypoints in the original RGB. Recheck visible finger contours and occlusion before any action judgment.",
        joint_order=["wrist",
                     "thumb_base", "thumb_mcp", "thumb_ip", "thumb_tip",
                     *[finger + "_" + part for finger in ("index", "middle", "ring", "pinky")
                       for part in ("mcp", "pip", "dip", "tip")]])
    if result["binding"] != binding:
        raise ValueError("Existing hand observation belongs to another source or actual replay")
    for index in indices:
        pr = p["frames"][str(index)]
        rgb, observed, provider_frame = original["frames"][index], hands["frames"][index], provider["frames"][index]
        if (abs(pr["original_source_time_s"] - rgb["source_time_s"]) > 1.e-8
                or abs(rgb["source_time_s"] - observed["source_time_s"]) > 1.e-8
                or abs(rgb["source_time_s"] - provider_frame["source_time_s"]) > 1.e-8):
            raise ValueError(f"Source, detector and registered camera clocks differ at F{index}")
        raw = manifest.parent / rgb["rgb"]
        traced = provider_path.parent / provider_frame["rgb"]
        if digest(raw) != digest(traced):
            raise ValueError(f"Detector and source camera read different RGB at F{index}")
        peers = [row for row in observed["hands"] if row.get("side_estimate") in allowed and row.get("uv_pixels") is not None]
        sides = {}
        for side in sorted(allowed):
            matches = [row for row in peers if row["side_estimate"] == side]
            if len(matches) != 1:
                sides[side] = dict(status="missing_or_ambiguous", estimates=len(matches))
                continue
            row = matches[0]
            points = rectified_hand_pixels(row["uv_pixels"], optics, calibration["intrinsics"])
            sides[side] = dict(status="estimated", detector_score=row.get("detector_score"), rectified_uv=points,
                               projected_hand_shape=projected_hand_shape(points))
            if row.get("joints_camera_m") is not None:
                sides[side]["spatial_hand_estimate"] = register_estimated_hand_shape(
                    row["joints_camera_m"], points, calibration["intrinsics"])
        result["frames"][str(index)] = dict(source_time_s=rgb["source_time_s"], raw_rgb_sha256=digest(raw),
                                             rectified_rgb_sha256=pr["rectified_rgb_sha256"],
                                             actual_control_index=pr["actual_control_index"], sides=sides)
    dump(output, result)
    return output


def matching_registered_hand_observations(execution, manifest, projection_file, *, model_sha, execution_sha):
    """Return only the optional workbench evidence belonging to the current source and archive."""
    from .stage_source import receipt

    path = projection_file.with_name("REGISTERED_HAND_OBSERVATIONS.json")
    if not path.is_file():
        return None
    _, source = receipt(execution.parent / "inputs")
    hand = Path(source.get("hand_reference") or "")
    if not hand.is_file():
        return None
    saved = _read(path)["binding"]
    camera = _read(projection_file)["binding"]
    if (camera.get("model_sha256") != model_sha or camera.get("replay_sha256") != execution_sha
            or saved.get("original_manifest_sha256") != digest(manifest)
            or saved.get("hand_reference_sha256") != source.get("input_sha256", {}).get(str(hand))
            or saved.get("hand_reference_sha256") != digest(hand)
            or any(saved.get(key) != value for key, value in camera.items())):
        return None
    return path
