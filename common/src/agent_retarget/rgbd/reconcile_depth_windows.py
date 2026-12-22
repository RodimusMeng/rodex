"""Reconcile agreeing repeated estimates of identical source observations.

Never averages across times. Disagreement keeps the existing depth and exports
an uncertainty mask; this numerical step does not constitute agent review.
"""
from pathlib import Path
import json, shutil
import numpy as np
from agent_retarget.common import dump, digest
from .da3_geometry import original_grid
from .rgbd_contract import load_manifest, intrinsics_at


def reconcile(manifest, original_rgb_manifest, cache, output, *, agreement_m=.01):
    manifest, original_rgb_manifest, cache, output=map(Path,(manifest,original_rgb_manifest,cache,output))
    m=load_manifest(manifest);original=json.loads(original_rgb_manifest.read_text())
    assert len(m['frames'])==len(original['frames'])
    observation_index={str((original_rgb_manifest.parent/f['rgb']).resolve()):i for i,f in enumerate(original['frames'])}
    predictions={};bindings={str(manifest):digest(manifest),str(original_rgb_manifest):digest(original_rgb_manifest)}
    for receipt in sorted(cache.glob('*.json')):
        record=json.loads(receipt.read_text()); identity=record['identity'];p=receipt.with_suffix('.npz')
        assert digest(p)==record['prediction_sha256']
        bindings[str(receipt)]=digest(receipt);bindings[str(p)]=digest(p)
        with np.load(p,allow_pickle=False) as z:depth=z['depth']
        assert len(depth)==len(identity['images'])
        for j,image in enumerate(identity['images']):
            source=Path(image['path']).resolve();i=observation_index[str(source)]
            assert digest(source)==image['sha256']
            assert original['frames'][i]['source_time_s']==m['frames'][i]['source_time_s']
            assert digest(manifest.parent/m['frames'][i]['rgb'])==image['sha256']
            K=intrinsics_at(m,i)
            assert np.allclose(K,identity['measured_K'][j],atol=1e-4,rtol=0)
            d=original_grid(depth[j],K,m['camera']['width'],m['camera']['height'])
            predictions.setdefault(i,[]).append(d)
    if output.exists():raise FileExistsError(output)
    shutil.copytree(manifest.parent,output)
    (output/'uncertainty').mkdir();rows=[]
    for i,f in enumerate(m['frames']):
        p=output/f['depth'];raw=np.load(p,allow_pickle=False);a=predictions.get(i,[])
        changed=np.zeros(raw.shape,bool);uncertain=np.zeros(raw.shape,bool)
        if len(a)>1:
            stack=np.stack(a);valid=np.isfinite(stack)&(stack>0)
            all_valid=valid.all(0)&np.isfinite(raw)&(raw>0)
            spread=np.max(stack,axis=0)-np.min(stack,axis=0)
            agree=all_valid&(spread<=agreement_m)
            uncertain=all_valid&~agree
            revised=raw.copy();revised[agree]=np.mean(stack[:,agree],axis=0)
            changed=revised!=raw
            np.save(p,revised)
        np.save(output/'uncertainty'/f'{i:08d}.npy',uncertain)
        np.save(output/'uncertainty'/f'{i:08d}_changed.npy',changed)
        rows.append(dict(frame=i,source_time_s=f['source_time_s'],repeat_count=len(a),
            changed_pixels=int(changed.sum()),disputed_pixels_preserved=int(uncertain.sum()),
            depth_sha256=digest(p)))
    for p,h in bindings.items():
        if digest(p)!=h:raise ValueError('Immutable cache/input changed during preparation')
    record=dict(schema='dex-same-observation-depth-reconciliation-v1',input_sha256=bindings,
        frames=rows,agreement_m=agreement_m,different_times_blended=False,
        disputed_depth_preserved=True,agent_review_complete=False,allowed_for_downstream=False,
        manifest=str(output/manifest.name),manifest_sha256=digest(output/manifest.name))
    dump(output/'CONSERVATIVE_PREPARATION.json',record)
    return output/manifest.name
