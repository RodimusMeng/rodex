"""Run the registered stability diagnostic from a Case Workbench job."""

import argparse
import json
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project / 'src'))

from agent_retarget.common import dump
from agent_retarget.rua.contact_stability import measure_contact_stability


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('request', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    dump(args.output, measure_contact_stability(json.loads(args.request.read_text())))
