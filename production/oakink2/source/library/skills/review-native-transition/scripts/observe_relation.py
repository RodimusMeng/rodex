"""Measure a source-node claim on existing RGB/FK/replay pixels. No model calls."""
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = ("#ff675a", "#50ddff", "#ffd764", "#de95ff", "#8ce990", "#ffb584")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def checked_image(spec):
    if digest(spec["path"]) != spec["sha256"]:
        raise ValueError("Image changed. Select the current evidence handle and mark its pixels again.")
    with Image.open(spec["path"]) as image:
        return image.convert("RGB")


def measurements(image, marks, axes):
    draw = ImageDraw.Draw(image)
    directions = []
    for i, name in enumerate(axes):
        mark = marks.get(name, {})
        points = mark.get("xy", [])
        if mark.get("visibility") == "occluded" or not points:
            return {"status": "unresolved", "feature": name, "reason": "occluded or missing"}
        if mark.get("basis") not in ("rgb_mark", "pose_estimate", "native_projection"):
            raise ValueError("Label each line as rgb_mark, pose_estimate or native_projection.")
        if len(points) < 2 or any(len(p) != 2 or not (0 <= p[0] < image.width and 0 <= p[1] < image.height) for p in points):
            raise ValueError("Mark pixel centres in the displayed pane, after its crop and resize.")
        uncertainty = float(mark["radius_px"])
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("Provide a finite nonnegative endpoint uncertainty in pane pixels.")
        points = [tuple(p) for p in points]
        dx, dy = (points[-1][j] - points[0][j] for j in (0, 1))
        length = math.hypot(dx, dy)
        color = COLORS[i % len(COLORS)]
        draw.line(points, fill=color, width=2)
        x, y = points[-1]
        draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
        if length <= 2 * uncertainty:
            return {"status": "unresolved", "feature": name, "reason": "direction inside marking uncertainty"}
        directions.append((math.atan2(dy, dx), math.asin(2 * uncertainty / length)))
    (first, a), (second, b) = directions
    signed = math.degrees(math.atan2(math.sin(second-first), math.cos(second-first)))
    return dict(status="measured", signed_clockwise_deg=signed,
                angle_deg=abs(signed), endpoint_error_bound_deg=math.degrees(a+b))


def visible_side(image, marks, axis, landmark):
    """The winding of three named image features, with bounded marking errors."""
    line, point = marks.get(axis, {}), marks.get(landmark, {})
    if (not line.get("xy") or not point.get("xy") or
            any(m.get("visibility") == "occluded" for m in (line, point))):
        return dict(status="unresolved", reason="missing or obscured transverse landmark")
    if len(line["xy"]) < 2 or len(point["xy"]) != 1 or point.get("basis") not in ("rgb_mark", "pose_estimate", "native_projection"):
        raise ValueError("Specify one identifiable off-axis material or anatomical landmark per pane.")
    (x, y), (u, v) = line["xy"][0], line["xy"][-1]
    px, py = point["xy"][0]
    if not all(0 <= a < image.width and 0 <= b < image.height for a,b in ((x,y),(u,v),(px,py))):
        raise ValueError("Transverse landmark lies outside this pane.")
    e, r = float(line["radius_px"]), float(point["radius_px"])
    if not all(math.isfinite(value) and value >= 0 for value in (e, r)):
        raise ValueError("Marking radii must be finite and nonnegative.")
    dx, dy = u-x, v-y
    length = math.hypot(dx, dy)
    area = dx*(py-y) - dy*(px-x)
    bound = 2*e*math.hypot(px-x,py-y) + length*(e+r) + 2*e*(e+r)
    ImageDraw.Draw(image).ellipse((px-3,py-3,px+3,py+3), outline="#ffd764", width=2)
    if length <= 2*e or abs(area) <= bound:
        return dict(status="unresolved", reason="side ambiguous within marking uncertainty")
    return dict(status="measured", side=1 if area > 0 else -1, signed_offset_px=area/length)


def paired_location(source, current, feature, sizes):
    """Difference between the midpoints of the same two material ends in pane pixels."""
    marks = [pane["marks"].get(feature, {}) for pane in (source, current)]
    if any(not mark.get("xy") or mark.get("visibility") == "occluded" for mark in marks):
        return dict(status="unresolved", reason="material ends not visible on both panes")
    if any(len(mark["xy"]) < 2 for mark in marks):
        raise ValueError("A location comparison needs the same two ordered material ends on both panes.")
    for m, (width,height) in zip(marks,sizes,strict=True):
        if m.get("basis") not in ("rgb_mark","pose_estimate","native_projection"):
            raise ValueError("Identify where each located feature came from.")
        if not all(len(p) == 2 and 0 <= p[0] < width and 0 <= p[1] < height for p in m["xy"]):
            raise ValueError("Location marks must lie on the indicated pane.")
        radius = float(m["radius_px"])
        if not math.isfinite(radius) or radius < 0:
            raise ValueError("Provide a finite nonnegative material marking radius.")
    (a,b),(c,d) = [(m["xy"][0],m["xy"][-1]) for m in marks]
    dx,dy = ((c[i]+d[i]-a[i]-b[i])/2 for i in (0,1))
    error = sum(float(m["radius_px"]) for m in marks)
    return dict(status="measured", midpoint_dx_px=dx, midpoint_dy_px=dy,
                midpoint_distance_px=math.hypot(dx,dy), marking_error_bound_px=error,
                exceeds_marking_error=math.hypot(dx,dy)>error)


def estimated_hand(image, hands, reg, rec, frame, side, card_sha, native=None):
    """Draw only contiguous segments with valid projections in this crop."""
    saved = hands["binding"]
    if (saved["original_manifest_sha256"] != card_sha
            or any(saved.get(k) != v for k, v in reg["binding"].items())):
        raise ValueError("Hand estimate belongs to a different source, camera, model or replay.")
    witness = hands["frames"][str(frame)]
    if (witness["rectified_rgb_sha256"] != rec["rectified_rgb_sha256"]
            or witness["actual_control_index"] != rec["actual_control_index"]
            or witness["source_time_s"] != rec["original_source_time_s"]):
        raise ValueError("Hand estimate belongs to another image or state.")
    obs = witness["sides"][side]
    if native is None and obs["status"] != "estimated":
        return {}, {"side": side, "status": obs["status"]}
    if "rendered_size_px" not in rec or "crop_px" not in rec:
        raise ValueError("Re-render this frame to record the rectified-pixel to pane transform.")
    sw, sh = reg["source_size_px"]
    rw, rh = rec["rendered_size_px"]
    x0, y0 = (rec["crop_px"] or [0, 0])[:2]
    points = {}
    landmarks = native.items() if native is not None else zip(hands["joint_order"], obs["rectified_uv"], strict=True)
    for name, uv in landmarks:
        if uv is None:
            continue
        x, y = (uv[0]+.5)*rw/sw-.5-x0, (uv[1]+.5)*rh/sh-.5-y0
        if 0 <= x < image.width and 0 <= y < image.height:
            points[name] = [x,y]
    draw = ImageDraw.Draw(image)
    order = hands["joint_order"]
    for i in range(5):
        chain = [order[0], *order[1+4*i:5+4*i]]
        for left, right in zip(chain, chain[1:]):
            if left in points and right in points:
                draw.line((tuple(points[left]), tuple(points[right])), fill=COLORS[i], width=1)
    return points, dict(side=side, status="projected_native" if native is not None else "estimated", projected_landmarks=len(points),
                        basis="projected native sites" if native is not None else "source pose estimator; verify contours on RGB")


def run(q, out):
    card = read(q["task_card"])
    phase = next((p for p in card["card"]["phases"] if p["id"] == q["phase_id"]), None)
    if phase is None:
        raise ValueError("Select a current source operation phase.")
    if len(q["axes"]) != 2 or len(set(q["axes"])) != 2 or not q["frames"]:
        raise ValueError("Choose two distinct directed features and at least one source frame.")
    stage = q["stage"]
    registered = stage == "dynamics"
    if stage not in ("kinematics", "dynamics"):
        raise ValueError("Select kinematics or dynamics.")
    reg = read(q["registered_projections"]) if registered else None
    hands = read(q["hand_observations"]) if q.get("hand_observations") and registered else None
    hand_sha = digest(q["hand_observations"]) if hands else None
    version = q["version_sha256"]
    if registered:
        if reg["binding"]["replay_sha256"] != version:
            raise ValueError("Replay differs from registration. Request views of this execution.")
    else:
        preview = read(q["fk_preview"])
        if (digest(q["reference"]) != version
                or preview["output_sha256"].get(str(Path(preview["prepared"])/"reference.npz")) != version):
            raise ValueError("FK reference changed. Obtain current candidate views.")
        revision = hashlib.sha256(json.dumps(preview["input_sha256"], sort_keys=True).encode()).hexdigest()
        fk_images = {view["sha256"]: view for view in read(q["fk_checkpoints"])["images"].values()
                     if view["reference_version"] == revision}
    report = dict(stage=stage, phase_id=phase["id"], phase_label=phase.get("label"),
                  task_card_sha256=digest(q["task_card"]), version_sha256=version, axes=q["axes"],
                  claim=q["claim"], alternative=q["alternative"], frames=[],
                  scope="Projected appearance. Depth ordering, loaded material faces and force need separate witnesses.")
    if registered:
        report["registration_sha256"] = digest(q["registered_projections"])
    projected = {}
    if q.get("native_hand_report"):
        if not hands:
            raise ValueError("Use matching registered hand observations with native landmarks.")
        audit = read(q["native_hand_report"])
        detail = audit["result"]
        if (audit["execution_sha256"] != version or audit["model_sha256"] != reg["binding"]["model_sha256"]
                or detail["camera_projections_sha256"] != report["registration_sha256"]
                or detail["source_observations_sha256"] != hand_sha or detail["side"] != q["side"]):
            raise ValueError("Native sites differ in hand side, camera, execution or source evidence.")
        projected = {r["frame"]: r for r in detail["frames"]}
        report["native_hand_report_sha256"] = digest(q["native_hand_report"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for row in q["frames"]:
        f = row["frame"]
        if type(f) is not int or not phase["start"] <= f <= phase["end"] or f in seen:
            raise ValueError("Use distinct source frames inside the selected phase.")
        seen.add(f)
        t = card["source"]["times_s"][f]
        if not math.isclose(t, row["source_time_s"], abs_tol=1.e-6, rel_tol=0):
            raise ValueError("Source frame and task-card clock disagree.")
        result = dict(frame=f, source_time_s=t)
        if registered:
            rec = reg["frames"][str(f)]
            if rec["image_sha256"] != row["pair"]["sha256"] or not math.isclose(t, rec["original_source_time_s"], abs_tol=1.e-6, rel_tol=0):
                raise ValueError("Registered comparison belongs to a different frame or image.")
            manifest_sha = rec.get("source_manifest_sha256") or (hands and hands["binding"]["original_manifest_sha256"])
            if manifest_sha != card["source"]["manifest_sha256"]:
                raise ValueError("The registered source differs from this semantic card.")
            pair = checked_image(row["pair"])
            w, h = rec.get("pane_size_px", reg["pane_size_px"])
            top = reg["pane_label_height_px"]
            if pair.size != (2*w, h+top):
                raise ValueError("Registered pane layout differs. Re-render this frame.")
            images = [pair.crop((x, top, x+w, top+h)) for x in (0, w)]
            result.update(pair_sha256=rec["image_sha256"], actual_state_time_s=rec["archived_state_time_s"],
                          control_index=rec["actual_control_index"], source_rgb_sha256=rec["rectified_rgb_sha256"],
                          source_identity_binding="manifest" if "source_manifest_sha256" in rec else "registered_hand_manifest")
        else:
            selected = row.get("pair") or row["current"]
            fk = fk_images.get(selected["sha256"])
            if fk is None or not math.isclose(fk["source_time_s"], t, rel_tol=0, abs_tol=1.e-6):
                raise ValueError("Choose a received FK image registered to this reference and source clock.")
            result.update(fk_event=fk["event_id"], reference_version=revision)
            if "pair" in row:
                meta = fk.get("source_camera_pair")
                if not meta or meta["frame"] != f:
                    raise ValueError("Select the FK pair rendered from this frame's registered source camera.")
                pair = checked_image(selected)
                w, h = meta["pane_size_px"]
                top = meta["label_height_px"]
                if pair.size != (2*w,h+top):
                    raise ValueError("FK pair layout changed; request a current matched observation.")
                images = [pair.crop((x,top,x+w,top+h)) for x in (0,w)]
                result.update(pair_sha256=selected["sha256"], source_camera_pair=meta,
                              view_binding="same source projection")
            else:
                images = [checked_image(row[role]) for role in ("source", "current")]
                result.update(image_sha256=[row[role]["sha256"] for role in ("source", "current")],
                              view_binding="different or unverified cameras; supplemental measurements only")
        canvas = Image.new("RGB", (sum(i.width for i in images), 2*max(i.height for i in images)+44), "#111820")
        draw = ImageDraw.Draw(canvas)
        x = 0
        mid = max(i.height for i in images)+22
        roll = q.get("roll_landmarks", {})
        if not isinstance(roll, dict) or any(axis not in q["axes"] for axis in roll):
            raise ValueError("Map a declared directed axis to its off-axis landmark.")
        for role, image in zip(("source", "current"), images):
            draw.text((x+4, 4), f"{role}  F{f}  {t:.3f}s", fill="white")
            canvas.paste(image, (x, 20))
            marks = dict(row[role+"_marks"])
            if hands and (role == "source" or projected):
                native = None
                if role == "current":
                    native_row = projected.get(f, {})
                    if native_row.get("comparison_sha256") != rec["image_sha256"]:
                        raise ValueError("Obtain native landmark projections for this comparison frame.")
                    native = native_row["native_landmarks"]
                points, result[role+"_hand_overlay"] = estimated_hand(
                    image, hands, reg, rec, f, q["side"], card["source"]["manifest_sha256"], native)
                for label, mark in list(marks.items()):
                    if "joints" in mark:
                        keys = mark["joints"]
                        marks[label] = dict(mark, basis="pose_estimate" if native is None else "native_projection", xy=[points[k] for k in keys]
                                            if all(k in points for k in keys) else [])
                report["hand_observations_sha256"] = hand_sha
            result[role] = measurements(image, marks, q["axes"])
            result[role]["marks"] = marks
            result[role]["transverse"] = {axis: visible_side(image, marks, axis, landmark)
                                          for axis, landmark in roll.items()}
            draw.text((x+4, mid+2), "   ".join(q["axes"]), fill="white")
            canvas.paste(image, (x, mid+20))
            x += image.width
        if (registered or "source_camera_pair" in result) and all(result[r]["status"] == "measured" for r in ("source", "current")):
            delta = result["current"]["signed_clockwise_deg"] - result["source"]["signed_clockwise_deg"]
            result["signed_delta_deg"] = (delta+180)%360-180
            result["combined_endpoint_error_bound_deg"] = sum(result[r]["endpoint_error_bound_deg"] for r in ("source","current"))
        same_grid = registered or "source_camera_pair" in result
        positions = q.get("position_features", [])
        if any(axis not in q["axes"] for axis in positions):
            raise ValueError("Choose a declared axis, with homologous material endpoints, for position comparison.")
        result["image_position_comparison"] = {
            label: paired_location(result["source"],result["current"],label,[im.size for im in images]) if same_grid
                else dict(status="unresolved",reason="unverified camera pair")
            for label in positions}
        result["visible_side_comparison"] = {}
        for axis in roll:
            left, right = (result[role]["transverse"][axis] for role in ("source", "current"))
            verdict = "unresolved"
            if same_grid and left["status"] == right["status"] == "measured":
                verdict = "same_projected_side" if left["side"] == right["side"] else "opposite_projected_side"
            result["visible_side_comparison"][axis] = verdict
        name = f"F{f:06d}.png"
        canvas.save(out/name)
        result.update(figure=name, figure_sha256=digest(out/name))
        report["frames"].append(result)
    (out/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    run(read(sys.argv[1]), sys.argv[2])
