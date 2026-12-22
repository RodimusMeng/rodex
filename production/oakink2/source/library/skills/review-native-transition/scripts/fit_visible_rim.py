"""Measure a visible circular rim in an authorized, calibrated image."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.optimize import least_squares

from agent_retarget.common import digest, dump


def fit(observation):
    """The known metric radius sets scale. An observed base resolves tilt ambiguity."""
    img = Path(observation["image"])
    if digest(img) != observation["image_sha256"]:
        raise ValueError("Source image differs from the observation receipt")
    transform = np.asarray(observation["camera_from_world"], dtype=float)
    k = np.asarray(observation["intrinsics"], dtype=float)
    pixels = np.asarray(observation["rim_pixels"], dtype=float)
    radius = float(observation["radius_m"])
    if (
        transform.shape != (4, 4) or k.shape != (3, 3)
        or pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 6
        or not all(np.isfinite(value).all() for value in (transform, k, pixels))
        or not np.isfinite(radius) or radius <= 0
    ):
        raise ValueError("Use a calibrated image, at least six visible rim pixels, and a measured radius")
    if (
        not np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)
        or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)
    ):
        raise ValueError("Camera transform must be rigid, with explicit direction camera_from_world")
    tip = observation.get("visible_axial_feature")
    if tip:
        measured = np.asarray(tip["pixels"], dtype=float)
        offset = float(tip["offset_along_outward_axis_m"])
        sigma = float(tip["uncertainty_px"])
        if measured.shape != (2,) or not np.isfinite(measured).all() or sigma <= 0 or not np.isfinite(offset + sigma):
            raise ValueError("The visible supporting feature requires pixel, axial offset and uncertainty")
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)] * radius

    def camera_axis(x):
        axis = np.r_[x[3:5], -1.]
        return axis / np.linalg.norm(axis)

    def project(points):
        p = points @ k.T
        return p[:, :2] / p[:, 2:]

    def residual(x):
        n = camera_axis(x)
        u = np.cross(n, [0., 1., 0.])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(n, u), n))
        sample = x[:3] + circle @ basis.T
        if np.any(sample[:, 2] <= 0):
            return np.full(len(pixels) + (2 if tip else 0), 1e5)
        projection = project(sample)
        error = np.linalg.norm(projection[None] - pixels[:, None], axis=-1).min(axis=1)
        if tip:
            marker = project((x[:3] + offset * n)[None, :])[0]
            error = np.r_[error, (marker - measured) / sigma]
        return error

    extent = float(np.ptp(pixels, axis=0).max())
    if extent < 1.:
        raise ValueError("The visible rim is unresolved at the supplied image scale")
    distance = 2 * radius * k[0, 0] / extent
    centre = np.linalg.solve(k, np.r_[pixels.mean(axis=0), 1.]) * distance
    limit = max(.2, 2. * distance)
    bounds = (np.r_[centre[:2] - limit, radius, -9., -9.],
              np.r_[centre[:2] + limit, distance + limit, 9., 9.])
    centre[2] = max(1.1 * radius, centre[2])
    fits = [
        least_squares(residual, np.r_[centre, a, b], bounds=bounds, loss="soft_l1", f_scale=2., max_nfev=160)
        for a in (-1, 0, 1) for b in (-1, 0, 1)
    ]
    fits.sort(key=lambda candidate: candidate.cost)
    best = fits[0]
    axis = transform[:3, :3].T @ camera_axis(best.x)
    world_centre = transform[:3, :3].T @ (best.x[:3] - transform[:3, 3])
    alternate_axes = []
    for candidate in fits[1:]:
        alt = transform[:3, :3].T @ camera_axis(candidate.x)
        if candidate.cost <= best.cost * 1.25 + 1 and alt @ axis < .97:
            alternate_axes.append(alt.tolist())
    return dict(
        source_time_s=float(observation["source_time_s"]), image_sha256=observation["image_sha256"],
        source_axis_world=axis.tolist(), rim_center_world_m=world_centre.tolist(), radius_m=radius,
        rim_fit_rms_px=float(np.sqrt(np.mean(best.fun[:len(pixels)] ** 2))),
        plausible_alternate_axes_world=alternate_axes, axial_feature_witnessed=bool(tip),
        scope="Registered monocular estimate. An ambiguous view requires another frame or material feature.",
    )


def run(request):
    return dict(samples=[fit(observation) for observation in request["observations"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("output")
    args = parser.parse_args()
    source = Path(args.request)
    dump(args.output, dict(run(json.loads(source.read_text())),
                           request_sha256=digest(source), script_sha256=digest(__file__)))
