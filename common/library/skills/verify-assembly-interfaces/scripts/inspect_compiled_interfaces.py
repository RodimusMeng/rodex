"""Measure a source-inventoried set of joins on a bound native model."""
from pathlib import Path
import argparse
import json

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.retarget.execution import restore_integration_state
from agent_retarget.rua.compiled_attachments import measure_attachment


def inspect(request):
    import mujoco

    model_path, state_path = (Path(request[name]) for name in ('model','initialization'))
    model = mujoco.MjModel.from_binary_path(str(model_path))
    with np.load(state_path,allow_pickle=False) as archive:
        state = archive['episode_initial_state' if 'episode_initial_state' in archive else 'initial_integration_state']
    data = restore_integration_state(model,state)
    mujoco.mj_forward(model,data)
    sites = request['sites']
    ids = [site['site_id'] for site in sites]
    if len(ids)!=len(set(ids)) or set(ids)!=set(request['required_sites']):
        raise ValueError('Measure each source-inventoried joint once with its own local region')
    reports = []
    for site in sites:
        choices = {key:site[key] for key in ('site_id','center_world_m','radius_m','tolerance_m')}
        report = {'site_id':site['site_id'],'layers':{}}
        for layer in ('visual','collision'):
            if layer == 'collision' and layer not in site:
                continue
            selector = site[layer]
            for name in (selector['first_geometry'],selector['second_geometry']):
                gid = model.geom(name).id
                if layer=='visual' and model.geom_rgba[gid,3]<=0:
                    raise ValueError(f'{name} does not contribute to the rendered surface')
                if layer=='collision' and not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                    raise ValueError(f'{name} is disabled for collision')
            report['layers'][layer] = measure_attachment(model,data,dict(**choices,**selector))
        reports.append(report)
    return dict(model_sha256=digest(model_path),initialization_sha256=digest(state_path),
                sites=reports, joined=all(layer['status']=='joined' for row in reports for layer in row['layers'].values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    dump(args.output,inspect(json.loads(args.request.read_text())))
