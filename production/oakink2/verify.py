"""Build and verify one OakInk2 release containing all three stages."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
IMPORTS = {
    "prelude": ("rua.prelude", "rua.scene_completion", "rua.prelude_oakink_raw",
                "rua.prelude_delivery", "scene_init.context_revision"),
    "kinematics": ("rua.kinematic_retarget", "rua.reference",
                   "rua.kinematic_return_owner", "retarget.kinematic"),
    "dynamics": ("rua.native_dynamics", "rua.native_operation_cycle", "rua.joint_control",
                 "rua.probe_trace", "rua.humanlike_control", "rua.case_workbench",
                 "retarget.reference_execution"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(root, name, digest):
    path = root / name
    if path.is_symlink() or Path(name).is_absolute() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Invalid path {name}")
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Source changed at {name}")
    return data


def verify_stage(folder, spec, inventory, compiled):
    expected = {k: v for k, v in inventory.items() if k not in spec["omit"]}
    expected.update(spec["overrides"])
    actual = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link")
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        content = path.read_bytes()
        actual[name] = sha(content)
        if name.endswith(".py") and actual[name] not in compiled:
            compile(content, name, "exec", dont_inherit=True)
            compiled.add(actual[name])
    tree = sha(json.dumps(actual, sort_keys=True, separators=(",", ":")).encode())
    if actual != expected or len(actual) != spec["files"] or tree != spec["digest"]:
        raise ValueError(f"Source inventory mismatch in {folder.name}")
    print(f"{folder.name}  {len(actual)} files  {tree}", flush=True)


def build(output, source_only):
    manifest = json.loads((ROOT / "release.json").read_bytes())
    inventory = manifest["sources"]
    if manifest["format"] != 1 or set(manifest["stages"]) != set(IMPORTS):
        raise ValueError("A complete three-stage release is required")
    base = {k: checked_file(ROOT / "source", k, h) for k, h in inventory.items()}
    bindings = [(row["stages"], checked_file(ROOT, row["file"], row["sha256"]))
                for row in manifest["bindings"]]
    compiled = set()
    for name, spec in manifest["stages"].items():
        folder = output / name
        for rel, content in base.items():
            if rel in spec["omit"]:
                continue
            dest = folder / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        edits = b"".join(data for stages, data in bindings if name in stages)
        if edits:
            subprocess.run(["git", "apply", "-p1", "--whitespace=nowarn", "-"],
                           input=edits, cwd=folder, check=True)
        verify_stage(folder, spec, inventory, compiled)
    print(f"Compiled {len(compiled)} unique Python sources", flush=True)
    if not source_only:
        for stage, modules in IMPORTS.items():
            code = ("import sys, importlib; sys.path.insert(0, sys.argv[1]); "
                    "[importlib.import_module('agent_retarget.' + m) for m in sys.argv[2:]]")
            subprocess.run([sys.executable, "-IB", "-c", code, str(output / stage / "src"),
                            *modules], check=True)
            print(f"{stage}  {len(modules)} imports passed", flush=True)
        subprocess.run([sys.executable, "-IB", str(ROOT / "smoke.py"),
                        str(output / "dynamics")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="keep the complete result in a new directory")
    parser.add_argument("--source-only", action="store_true",
                        help="check every file and compile Python without loading optional packages")
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Choose a new output directory")
    with tempfile.TemporaryDirectory() as temporary:
        result = Path(temporary).resolve()
        build(result, args.source_only)
        if args.output:
            shutil.copytree(result, args.output)
    print("Complete three-stage release verified")


if __name__ == "__main__":
    main()
