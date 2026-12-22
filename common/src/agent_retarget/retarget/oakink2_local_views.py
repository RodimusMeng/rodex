"""Read the exact official calibrated PNG from the locally verified release."""
from agent_retarget.site_config import ROOT as _rodex_root
import functools
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = _rodex_root
RELEASE = ROOT / "data/OakInk2_official"
WAVE = ROOT / "infra/releases"


@functools.lru_cache(maxsize=8)
def member_offsets(path, size, mtime_ns):
    with tarfile.open(path, "r:") as archive:
        members = {}
        for member in archive:
            if member.isfile() and member.name.endswith(".png"):
                if member.name in members:
                    raise ValueError("Repeated RGB member")
                members[member.name] = (member.offset_data, member.size)
    return members


def metadata_for_release(raw, source, expected):
    """Recover the exact registered document for either official preparer's layout."""
    record = json.loads(raw)
    if record.get("source_sequence") != source:
        raise ValueError("Local camera metadata belongs to a different sequence")
    if hashlib.sha256(raw).hexdigest() == expected:
        return record
    # The full-release preparer and the earlier training cohort describe the
    # same exact frame mapping in different published JSON layouts.
    fields = ("source_sequence", "cam_def", "cam_selection", "numeric_file")
    if (set(record) == set(fields) | {"frame_mapping", "motion_fps", "image_fps_nominal"}
            and record["frame_mapping"] == "Exact official source frame IDs"):
        training = {name: record[name] for name in fields}
        training.update(frame_mapping="Exact official shared frame IDs; no nearest-frame guess or fitted offset.",
                        image_fps_nominal=record["image_fps_nominal"], motion_fps=record["motion_fps"],
                        original_images_available_separately=True)
        published = (json.dumps(training, indent=2, allow_nan=False) + "\n").encode()
        if hashlib.sha256(published).hexdigest() == expected:
            return training
    raise ValueError("Local camera metadata differs from the bound release")


def camera_serials(source, expected, path):
    # A bound path may be replaced between calls. Cache the small verified
    # document by its bytes so a warm read checks the same identity as a cold one.
    return _camera_serials(source, expected, path.read_bytes())


@functools.lru_cache(maxsize=32)
def _camera_serials(source, expected, raw):
    record = metadata_for_release(raw, source, expected)
    mapping = {name: serial for serial, name in record["cam_def"].items()}
    if len(mapping) != len(record["cam_def"]):
        raise ValueError("Ambiguous source camera serial")
    return mapping


@functools.lru_cache(maxsize=2)
def camera_hashes(revision):
    folder = WAVE / "derived_asset_cache/release_indices"
    raw = (folder / "dataset.json").read_bytes()
    receipt = json.loads((folder / "dataset.receipt").read_bytes())
    if receipt["release"] != revision or hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError("Local camera registry changed")
    return {r["source_sequence"]: r["file_hashes"]["camera_metadata"] for r in json.loads(raw)["sources"]}


def local_frame(source, view, index, frame, clock, *, camera_metadata=None):
    if Path(source).name != source or clock["source"] != source:
        raise ValueError("Unbound local RGB sequence")
    relative = "data/" + source + ".tar"
    verified = json.loads((RELEASE / "metadata/DOWNLOAD_STATUS.json").read_bytes())
    entry = verified["verified"].get(relative)
    if not entry or verified["revision"] != clock["archive_revision"]:
        raise FileNotFoundError("Awaiting locally verified RGB archive: " + relative)
    path = (RELEASE / "release" / relative).resolve(strict=True)
    if not path.is_relative_to((RELEASE / "release").resolve()):
        raise ValueError("Local archive leaves release root")
    stat = path.stat()
    if (entry["sha256"], entry["size"], entry["mtime"]) != (clock["archive_sha256"], stat.st_size, stat.st_mtime_ns):
        raise ValueError("Local RGB archive does not match its verification receipt")
    metadata_path = Path(camera_metadata) if camera_metadata else WAVE / "ready" / source / "derived_provided/camera.json"
    serial = camera_serials(source, camera_hashes(verified["revision"])[source], metadata_path)[view]
    member = f"{source}/{serial}/{frame:06d}.png"
    offset, count = member_offsets(path, stat.st_size, stat.st_mtime_ns)[member]
    with path.open("rb") as archive:
        archive.seek(offset)
        encoded = archive.read(count)
    if len(encoded) != count:
        raise ValueError("Incomplete local RGB member")
    return {"camera_array_index": index, "bytes": count, "archive_member": member}, encoded
