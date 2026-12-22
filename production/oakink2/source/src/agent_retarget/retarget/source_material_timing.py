"""Summarize already registered image-plane material velocities on the original action clock."""
import numpy as np


def summarize_material_pace(intervals, settings, reference_intervals=None):
    """Use contiguous witnesses to distinguish an observed move, quiet interval and reversal."""
    pace = float(settings["quiet_speed_px_s"])
    axis = np.asarray(settings["direction_xy"], dtype=float)
    if not np.isfinite(pace) or pace < 0 or axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
        raise ValueError("Provide a measured quiet-speed tolerance and a nonzero direction in the source pixel frame.")
    axis /= np.linalg.norm(axis)
    material = settings["material_index"]
    reference_material = settings.get("reference_material_index", 0)
    if material not in (0, 1) or reference_material not in (0, 1):
        raise ValueError("Select the first or second witnessed endpoint (index 0 or 1).")
    ref = {tuple(row["source_frames"]): row for row in reference_intervals or []}
    windows = settings["windows"]
    if not windows:
        raise ValueError("Specify the original frame range for each event that needs a timing check.")
    reports = []
    for window in windows:
        first, last = window["source_frames"]
        if not isinstance(first, int) or not isinstance(last, int) or first >= last:
            raise ValueError("Each event needs an increasing pair of source frame indices.")
        tracks = {"source": [], "replay": []}
        for row in intervals:
            start, end = row["source_frames"]
            if start < first or end > last or end != start + 1:
                continue
            ref_row = ref.get((start, end))
            if reference_intervals is not None and ref_row is None:
                continue
            for role in tracks:
                v = np.asarray(row[role]["endpoint_mean_velocity_px_s"][material], dtype=float)
                uncertainty = row["source_endpoint_velocity_uncertainty_px_s"] if role == "source" else 0.
                if ref_row is not None:
                    v = v - ref_row[role]["endpoint_mean_velocity_px_s"][reference_material]
                    if role == "source":
                        uncertainty += ref_row["source_endpoint_velocity_uncertainty_px_s"]
                speed = float(np.linalg.norm(v))
                forward = float(v @ axis)
                state = "quiet" if speed+uncertainty <= pace else "moving" if speed-uncertainty > pace else "uncertain"
                sign = 1 if forward > pace+uncertainty else -1 if forward < -pace-uncertainty else 0
                tracks[role].append((start, end, speed, state, sign))
        result = {"event": window["event"], "source_frames": [first, last],
                  "paired_intervals": len(tracks["source"]), "expected_intervals": last-first}
        for role, values in tracks.items():
            moving = []
            pauses = []
            reversals = []
            prior_end = orientation = None
            for start, end, speed, state, sign in values:
                if start != prior_end or state == "uncertain":
                    orientation = None
                if state == "moving":
                    moving.append([start, end])
                if state == "quiet":
                    if pauses and pauses[-1][1] == start:
                        pauses[-1][1] = end
                    else:
                        pauses.append([start, end])
                if sign:
                    if orientation is not None and orientation[0] != sign:
                        reversals.append([orientation[1], end])
                    orientation = (sign, end)
                prior_end = end
            strongest = max(values, key=lambda row: row[2], default=None)
            result[role] = {
                "first_observed_moving_interval": moving[0] if moving else None,
                "quiet_intervals_frames": pauses,
                "direction_changes_frames": reversals,
                "observed_peak_interval": list(strongest[:2]) if strongest else None,
                "observed_peak_px_s": strongest[2] if strongest else None,
                "observed_median_px_s": float(np.median([r[2] for r in values])) if values else None,
            }
        reports.append(result)
    return dict(windows=reports, coordinate_basis="relative_to_registered_material" if reference_intervals is not None else "source_camera_image",
                interpretation="Timing is measured on mutually available adjacent intervals. Peak and onset are observations within that coverage. Translation relative to a reference still contains parallax and camera roll. Replay pixel velocities use the supplied source-camera registration.")
