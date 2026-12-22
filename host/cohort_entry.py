"""Stable cohort entry. Select the one immutable installed production host."""
from pathlib import Path
import os
import runpy
import sys

entry=Path(__file__).absolute()
if entry.name=='cohort_entry.py':
    raise RuntimeError('Install the cohort adapter at its bound entry point before running it')
cohort=entry.parent.parent if entry.parent.name=='downstream' else entry.parent
pool=cohort.parents[1]
sys.path.insert(0,str(pool))
from unified_production import launcher
os.environ['OAKINK2_ISOLATED_BATCH_ROOT']=str(cohort)
roles={'follow.py':'cohort_follow','audit.py':'prelude_audit','batch.py':
       'downstream' if entry.parent.name=='downstream' else 'prelude'}
role=roles[entry.name]
path=launcher(pool,role)
if __name__=='__main__':
    runpy.run_path(str(path),run_name='__main__')
else:
    globals().update({k:v for k,v in runpy.run_path(str(path)).items() if not k.startswith('__')})
