"""Typed RGB/Depth observation -> metric scene -> full sensor verification.

Visual hypotheses identify visible features. Numerical tools independently fit
geometry; contact-like silhouettes never create unobserved load-bearing solids.
"""
from pathlib import Path
import argparse,json
from .rgbd_contract import InputError


def prepare(manifest,gravity_reference,output,observation=None,support_observation=None):
    from .support_observation import query
    from .support_factors import fit
    from .measured_scene import build
    from .scene_depth_audit import check
    from .scene_proposal import validate
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new immutable scene preparation revision')
    output.mkdir(parents=True)
    if support_observation:
        support=Path(support_observation)
    else:
        query(manifest,observation,output/'observation')
        support=output/'observation/SUPPORT_OBSERVATION.json'
    fit(manifest,support,output/'factors')
    factors=output/'factors/SUPPORT_FACTORS.json'
    scene=build(manifest,factors,output/'geometry',gravity_reference)
    for name in ['OBSERVED_SCENE.json']:
        (output/name).write_bytes((output/'geometry'/name).read_bytes())
    if scene['state']!='proposed':raise InputError('Scene geometry unresolved: '+repr(scene['blocking_reasons']))
    check(manifest,output/'OBSERVED_SCENE.json',factors,output/'FULL_DEPTH_AUDIT.json')
    return validate(output/'OBSERVED_SCENE.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['manifest','gravity-reference','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--observation',type=Path);p.add_argument('--support-observation',type=Path,
        help='Reuse an exact preserved visual answer; never redraw it to chase acceptance')
    a=p.parse_args();r=prepare(a.manifest,a.gravity_reference,a.output,a.observation,a.support_observation)
    print(json.dumps(dict(state=r['state'],source_frames=r['source_frames'],physical_admission=False)))
