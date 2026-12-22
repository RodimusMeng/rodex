"""Run a source-backed contact repair rehearsal in the case workbench."""

import argparse
import json
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project / 'src'))

from agent_retarget.common import dump
from agent_retarget.rua.contact_repair import probe_native_contact_repair


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('request', type=Path)
    cli.add_argument('report', type=Path)
    args = cli.parse_args()
    report = probe_native_contact_repair(json.loads(args.request.read_text()), args.report.parent)
    dump(args.report, report)
