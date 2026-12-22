"""Dispatch Prelude's verified per-instance mask and geometry recovery workers."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from agent_retarget.common import dump
from agent_retarget.rgbd.rgbd_contract import load_manifest, relative_file
from agent_retarget.rgbd.segmentation import observed_mask

from .perception import digest
from .program import InfrastructureToolError, ToolFeedbackError


def _bind(path):
    return dict(path=str(path),sha256=digest(path))


def _worker(host, provider, tag, signature, module, arguments, output):
    key = sha256(json.dumps([tag,signature,host.providers[provider]['input_sha256']],
                            sort_keys=True).encode()).hexdigest()
    for folder in sorted(host.root.glob(f'{provider}_[0-9][0-9][0-9]')):
        request=folder/'REQUEST.json'
        receipt=folder/'RECOVERY_PRODUCT.json'
        if not request.is_file() or json.loads(request.read_text()).get('dispatch_key')!=key:
            continue
        if receipt.is_file():
            binding=json.loads(receipt.read_text())
            if _bind(binding['path'])!=binding:
                raise ValueError('A retained recovery product changed')
            return binding,'reused'
        execution=folder/'EXECUTION.json'
        if execution.is_file():
            state=json.loads(execution.read_text()).get('state')
            destination=folder/output
            finished=destination if destination.is_file() else destination/'RECOVERY_MASKS.json'
            if state=='complete' and finished.is_file() and (folder/'PROVIDER_ORIGIN.json').is_file():
                binding=_bind(finished)
                dump(receipt,binding)
                return binding,'recovered'
            if state=='provider_error':
                return None,'previous_provider_error'
    try:
        folder=host._reserve(provider,dict(role=tag,dispatch_key=key))
        destination=folder/output
        host._run(provider,folder,module,arguments(destination))
    except InfrastructureToolError:
        raise
    except ToolFeedbackError as exc:
        return None,str(exc)
    binding=_bind(destination if destination.is_file() else destination/'RECOVERY_MASKS.json')
    dump(folder/'RECOVERY_PRODUCT.json',binding)
    return binding,'complete'


def recover_object(host, initial, mask_handle, asset_handle, reason, phase_id, hand_handle, *, rgb_preferred=False):
    parent=host._resolve(host.objects,initial['object_handle'])
    original=json.loads(parent['objects'].read_text())
    metric=host.metric_manifest()
    spec=load_manifest(metric)
    asset_index=int(asset_handle.removeprefix('asset_'))
    handle=original['initial_mask_provenance']['object_handle']
    successful=original['initial_registration_success']
    origin=host._resolve(host.masks,mask_handle)
    observed={}
    for name in host.masks:
        paths=host._resolve(host.masks,name)
        items=json.loads(paths['seeds'].read_text())['objects']
        if name.startswith('input_mask_') and name!=f'input_mask_{handle}':
            continue
        for item in items:
            if item['handle']==handle:
                other=observed_mask(host.manifest,paths['seeds'],paths['masks'],handle)
                observed[other['seed_index']]=(paths,other)
    index=original['seed_frame_index']
    # The actual seed of the parent has priority over another prompt on the same frame.
    observed[index]=(origin,observed_mask(host.manifest,origin['seeds'],origin['masks'],handle))
    recovery=dict(parent_track=_bind(parent['objects']),observed_seeds=[
        {key:_bind(paths[key]) for key in ('seeds','masks')} for paths,_ in observed.values()],
        recovery_masks=[],geometry_anchors=[],rgb_template_recovery=True)
    if host.source_operation:
        operation=host.source_operation
        recovery['recovery_phases']=[
            dict(id=phase['id'],start=phase['start'],end=phase['end'],
                 task_card_sha256=operation.binding['sha256'],observed=operation.evidence_frames(phase['id']))
            for phase in operation.phases.values()]
    notes={}
    if not successful and 'sam3d' in host.providers:
        cfg=host.providers['sam3d']
        _,seed=observed[index]
        mask=seed['mask_root']/seed['initial_mask']
        mesh=relative_file(metric.parent,spec['object_assets'][asset_index]['mesh'])
        # Estimated depth may be the reason FP failed. Use SAM3D's own
        # pointmap in that case and verify in the original RGB grid.
        use_depth=not rgb_preferred and spec['frames'][index]['depth_source']=='measured'
        product,status=_worker(host,'sam3d','object_registration_fallback',
            [_bind(metric),_bind(mask),_bind(mesh),index,use_depth],
            'agent_retarget.rgbd.sam3d_alignment',
            lambda destination:['--source',cfg['source'],'--config',cfg['config'],'--manifest',metric,
                '--mask',mask,'--asset-index',asset_index,'--frame',index,'--output',destination,
                *(['--use-depth'] if use_depth else [])], 'POSE.json')
        report=json.loads(Path(product['path']).read_text()) if product else {}
        notes['sam3d']=report.get('state',status)
        if report.get('state')=='supported':
            recovery['geometry_anchors'].append(product)
    elif not successful:
        notes['sam3d']='provider_not_configured'
    if 'sam' in host.providers:
        cfg=host.providers['sam']
        # Propagate independently from the original prompt and (when present)
        # a seed in a different temporal region. Never change object identity.
        separated=max(observed,key=lambda i:abs(i-index))
        origins=[separated,index] if abs(separated-index)>4 else [index]
        phases=recovery.get('recovery_phases',[])
        from agent_retarget.rgbd.object_recovery import recovery_samples

        samples=recovery_samples(original['frames'],phases,observed)
        visible=set(observed)
        for anchor in origins:
            paths,seed=observed[anchor]
            adjacent=[i for i in (anchor-1,anchor+1,anchor-2,anchor+2) if 0<=i<len(spec['frames'])
                      and i not in observed and not original['frames'][i]['object_estimates']]
            requested=list(dict.fromkeys([*samples[:len(phases)],*adjacent,*samples]))[:16]
            product,status=_worker(host,'sam','object_mask_recovery',
                [_bind(host.manifest),_bind(paths['seeds']),_bind(paths['masks']),handle,requested],
                'agent_retarget.rgbd.segmentation',
                lambda destination:['recover','--manifest',host.manifest,'--seeds',paths['seeds'],
                    '--masks',paths['masks'],'--handle',handle,'--checkpoint',cfg['checkpoint'],
                    '--source',cfg['source'],'--bpe',cfg['bpe'],'--output',destination,
                    '--sample-indices',*requested], 'video_masks')
            notes.setdefault('sam_video',{})[str(anchor)]=status
            if product:
                recovery['recovery_masks'].append(product)
                rows=json.loads(Path(product['path']).read_text())['frames']
                visible.update(row['frame_index'] for row in rows)
                if len(visible)>=.90*len(spec['frames']):
                    break
        notes['fresh_instance_prompt_frames']=[i for i in samples if i not in visible]
    if len(observed)==1 and not recovery['recovery_masks'] and not recovery['geometry_anchors']:
        return dict(initial,recovery_status=notes)
    try:
        result=host._track_seed(mask_handle,asset_handle,reason,phase_id,hand_handle,recovery=recovery,
                                rgb_preferred=rgb_preferred)
    except ToolFeedbackError as exc:
        notes['foundationpose']=str(exc)
        return dict(initial,recovery_status=notes)
    states=Counter(f['diagnostics'].get('state','retained') for f in original['frames'] if not f['object_estimates'])
    if seed_review:=initial.get('seed_orientation_review'):
        result=dict(result,seed_orientation_review=seed_review)
    return dict(result,recovery_status=notes,original_failure_counts=dict(states))
