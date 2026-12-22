"""Explain whether a fit realized the explicitly chosen material interfaces.
These are geometry/reach diagnostics, not an inferred task intention or force proof.
"""
import math

def assess(chosen, *, expected_error_m=.005, minimum_opposition=.5):
 if not 0<expected_error_m<=.05 or not -1<=minimum_opposition<=1:raise ValueError('Declare finite material review bands')
 out=[]
 for x in chosen.get('measurements',[]):
  e=float(x['material_error_m']);n=float(x['normal_opposition'])
  if not math.isfinite(e)or not math.isfinite(n):raise ValueError('Nonfinite material fit')
  problems=[]
  if e>expected_error_m:problems.append('selected material region not reached')
  if n<minimum_opposition:problems.append('material faces do not oppose as requested')
  out.append(dict(actor=x['actor'],segment=x.get('segment'),material_error_m=e,normal_opposition=n,issues=problems))
 return dict(rows=out,has_material_conflict=any(x['issues']for x in out),review_bands=dict(material_error_m=expected_error_m,normal_opposition=minimum_opposition),next_action='If interfaces conflict, reconsider anatomical orientation/which material side is reachable, selected region and palm center, then refit and view the whole hand before adding force or penetration.',force_measured=False,task_success=None)
