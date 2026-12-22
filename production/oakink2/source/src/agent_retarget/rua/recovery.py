"""Separate agent context; shared real solver and immutable upstream solution."""
from pathlib import Path
from .retarget import retarget


def recovery(solution, failed_candidate, output, **options):
    if not (Path(failed_candidate)/'execution/EXECUTION.json').is_file():
        raise ValueError('Recovery needs actual first-attempt execution evidence')
    return retarget(solution, output, recovery_from=failed_candidate, **options)
