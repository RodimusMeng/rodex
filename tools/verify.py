"""Run public offline checks in isolated Python processes. No production services required."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble import build, source_sets, STAGES, ROOT


def check_failure(action):
    try:
        action()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError("Unexpectedly accepted a modified release")


def main():
    with tempfile.TemporaryDirectory(prefix="rodex-release-") as directory:
        scratch = Path(directory).resolve()
        destination = scratch / "release"
        report = build(destination)
        for script in ("selection.py", "history.py"):
            subprocess.run([sys.executable, "-IB", str(ROOT/"tests"/script)],
                           cwd=scratch, check=True, stdin=subprocess.DEVNULL)
        check_failure(lambda: build(destination))
        for role in STAGES:
            worker = destination / role
            for case, extra in (("physics", []), ("storage", []), ("handoffs", []), ("recovery", [role])):
                subprocess.run(
                    [sys.executable, "-IB", str(ROOT / "tests" / (case + ".py")),
                     str(worker), *extra], check=True, cwd=scratch, stdin=subprocess.DEVNULL,
                )
        # Exercise ambiguous ownership and identity loss on a throwaway source copy.
        clone = scratch / "sources"
        for name in ("common", "roles"):
            shutil.copytree(ROOT / name, clone / name)
        shutil.copyfile(ROOT / "release.json", clone / "release.json")
        key = next((clone / "common").rglob("*.py")).relative_to(clone / "common")
        extra = clone / "roles" / "dynamics" / key
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes((clone / "common" / key).read_bytes())
        check_failure(lambda: source_sets(clone))
        extra.unlink()
        extra.symlink_to(clone / "common" / key)
        check_failure(lambda: source_sets(clone))
        extra.unlink()
        with (clone / "common" / key).open("ab") as stream:
            stream.write(b"\n")
        check_failure(lambda: source_sets(clone))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
