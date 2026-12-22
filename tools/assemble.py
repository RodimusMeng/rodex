"""Build the three workers of one pinned release, without loading profiles or running agents."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("prelude", "kinematics", "dynamics")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(items):
    serialized = json.dumps(items, sort_keys=True, separators=(",", ":"))
    return sha(serialized.encode())


def scan(root):
    require(root.is_dir() and not root.is_symlink(), f"Invalid source root {root}")
    for directory, subdirs, files in os.walk(root):
        base = Path(directory)
        for name in sorted(subdirs + files):
            p = base / name
            require(not p.is_symlink(), f"Symbolic link in build inputs {p}")
        for name in sorted(files):
            p = base / name
            require(p.is_file(), f"Non-file build input {p}")
            yield p.relative_to(root).as_posix(), p


def source_sets(root=ROOT):
    """A component can supply each path exactly once. No implicit precedence."""
    lock = json.loads((root / "release.json").read_bytes())
    require(lock["schema"] == "rodex-release-v1" and set(lock["stages"]) == set(STAGES),
            "Expected one three-stage release")
    entries = {name: {} for name in STAGES}
    inventory = {}
    roles = root / "roles"
    require(not roles.is_symlink() and roles.is_dir(), "Invalid role directory")
    for group in [root / "common", *sorted(roles.iterdir())]:
        included = STAGES if group.name == "common" else group.name.split("+")
        require(included and list(included) == [s for s in STAGES if s in included],
                f"Unknown or duplicate role {group.name}")
        for key, path in scan(group):
            require(key.startswith(("src/", "library/")), f"Unexpected input {key}")
            content = path.read_bytes()
            if key.endswith(".py"):
                compile(content, key, "exec", dont_inherit=True)
            checksum = sha(content)
            inventory[path.relative_to(root).as_posix()] = checksum
            for stage in included:
                require(key not in entries[stage], f"Duplicate module {stage}/{key}")
                entries[stage][key] = (path, checksum)
    require(fingerprint(inventory) == lock["tree"], "Source tree differs from the pinned release")
    for stage, entries_for_stage in entries.items():
        digest = fingerprint({k: v[1] for k, v in entries_for_stage.items()})
        require(digest == lock["stages"][stage]["public_view"], f"Wrong component for {stage}")
    return lock, entries


def private_files(stage, records, pins, site):
    """Use only the release's byte-exact site bindings and non-public dependencies."""
    spec = pins[stage]
    directory = site / stage
    listing = directory / "RELEASE_MANIFEST.json"
    require(not directory.is_symlink() and not listing.is_symlink(), "Invalid site component")
    raw = listing.read_bytes()
    require(sha(raw) == spec["manifest"], f"Wrong site manifest for {stage}")
    data = json.loads(raw)
    require(data["format"] == 1 and len(data["files"]) == spec["files"], "Unexpected release format")
    missing = set(records) - set(data["files"])
    require(missing == {"src/agent_retarget/site_config.py"}, f"Missing dependencies in {stage}")
    require(len(records) - 1 == spec["source_count"], "Unexpected source count")
    reused = 0
    for name, row in sorted(data["files"].items()):
        path = directory / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and "\\" not in name
                and Path(name).as_posix() == name and name != listing.name, "Invalid manifest path")
        if name in records and records[name][1] == row["sha256"]:
            path = records[name][0]
            reused += 1
        else:
            require(path.resolve(strict=True) == path and path.is_file(), f"Missing site file {name}")
        yield name, path, row["sha256"], row["executable"]
    require(reused == spec["unchanged_bytes"], "Unexpected shared source coverage")
    yield listing.name, listing, spec["manifest"], False


def build(out, site=None):
    lock, entries = source_sets()
    require(not out.is_symlink() and not out.exists(), "Choose a new empty output path")
    out = out.absolute()
    require(not out.resolve().is_relative_to(ROOT), "Build outside the checkout")
    if site is not None:
        site = site.resolve(strict=True)
        require(not out.resolve().is_relative_to(site), "Build outside the site inputs")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=out.parent, prefix=".assembling-"))
    pool = {}
    try:
        for stage, files in entries.items():
            if site is None:
                rows = ((k, v[0], v[1], False) for k, v in files.items())
            else:
                rows = private_files(stage, files, lock["stages"], site)
            for key, path, checksum, executable in rows:
                blob = path.read_bytes()
                require(sha(blob) == checksum, f"Changed component input {stage}/{key}")
                dest = staging / stage / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                signature = (checksum, executable)
                if signature in pool:
                    os.link(pool[signature], dest)
                else:
                    with dest.open("xb") as handle:
                        handle.write(blob)
                    dest.chmod(0o555 if executable else 0o444)
                    pool[signature] = dest
                require(sha(dest.read_bytes()) == checksum, f"Readback failed for {stage}/{key}")
        require(not out.is_symlink() and not out.exists(), "Build destination changed")
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"tree": lock["tree"], "flavor": "site" if site else "source",
            "stages": list(STAGES), "distinct_files": len(pool)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New directory outside this checkout")
    cli.add_argument("--site", type=Path, help="Matching private input directory, with one child per role")
    args = cli.parse_args()
    print(json.dumps(build(args.output, args.site), indent=2))
