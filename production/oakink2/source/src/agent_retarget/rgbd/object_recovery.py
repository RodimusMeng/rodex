"""Select new observed anchors and preserve previously supported object poses."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .rgbd_contract import intrinsics_at, relative_file, rigid_transform
from .visual_evidence import digest


def rgb_window_state(review):
    state = review['state']
    if state in ('need_new_visible_seed', 'rgb_continuity_lost'):
        return 'insufficient_rgb_evidence'
    if state == 'fp_tracked' and review.get('fp_feature_error_px', 0) > 5:
        return 'pose_conflicts_with_rgb'
    return 'supported'


def short_window_recovery_advice(report):
    """Route pose, visibility and registration failures to different evidence."""
    checks = report.get('frame_checks', ())
    if report.get('seed_mask_iou') is not None and report['seed_mask_iou'] < .55:
        return dict(kind='seed_projection_mismatch', next='Verify instance mask, calibration and mesh at the seed. '
                    'Revise the pose hypothesis after those inputs agree.')
    states = {row.get('state') for row in checks if not row['has_pose']}
    if 'pose_conflicts_with_rgb' in states:
        return dict(kind='pose_conflict', next='Inspect directional surface features or another visible face. '
                    'Keep the supported segment and test its unresolved boundary.')
    if 'insufficient_rgb_evidence' in states:
        return dict(kind='insufficient_rgb_evidence', next='Choose the next visible instance anchor with '
                    'identifiable surface features. Keep ambiguous frames provisional.')
    if states & {'provider_frame_error', 'seed_registration_rejected'}:
        return dict(kind='registration_or_input_error', next='Read the exact worker error before changing seeds. '
                    'Inspect registered depth and mask or use a justified RGB seed.')
    return dict(kind='supported_in_tested_frames' if checks and all(row['has_pose'] for row in checks) else 'unresolved')


def gaps(frames):
    missing = [i for i, row in enumerate(frames) if not row['object_estimates']]
    if not missing:
        return []
    groups = []
    start = last = missing[0]
    for index in missing[1:]:
        if index != last + 1:
            groups.append((start, last))
            start = index
        last = index
    return groups + [(start, last)]


def select_anchor(frames, masks, phases, tried, seed_index, observed_seeds=()):
    """Prefer visible observations in unfilled semantic windows, including after a loss."""
    size = next(iter(masks.values())).size if masks else 1
    choices = []
    for start, end in gaps(frames):
        for index, mask in masks.items():
            if index in tried or not start <= index <= end:
                continue
            y, x = np.nonzero(mask)
            if len(x) < 64:
                continue
            phase = next((p for p in reversed(phases) if p['start'] <= index <= p['end']), None)
            interior = np.mean((x > 1) & (x < mask.shape[1]-2) & (y > 1) & (y < mask.shape[0]-2))
            if interior < .85 or len(x) > .6*size:
                continue
            local = sum(bool(masks.get(i, np.empty(0)).any()) for i in range(index-2,index+3))
            # Prefer visible area and temporal support within a node. A frame
            # before the loss can also anchor the backward side of a gap.
            node_sample = phase is not None and index in phase['observed']
            centre_distance = abs(index - (start+end)/2)
            nearest_attempt=min((abs(index-j) for j in tried),default=0)
            attempts_in_phase = sum(phase['start'] <= i <= phase['end'] for i in tried) if phase else 0
            score = (index in observed_seeds, -attempts_in_phase, len(x)**.5 * interior * (
                     1 + .15*local + .15*node_sample + .025*min(nearest_attempt,12)),
                     -centre_distance, index >= seed_index, -index)
            choices.append((score, index, start, end, phase['id'] if phase else None))
    return max(choices)[1:] if choices else None


def recovery_samples(frames, phases, observed, budget=16):
    """Spend the first observations on different unresolved operation windows."""
    by_window = []
    missing = {i for i, frame in enumerate(frames) if not frame['object_estimates'] and i not in observed}
    for phase in phases:
        first, last = phase['start'], phase['end']
        middle = (first + last) // 2
        possible = sorted(missing.intersection(range(first, last + 1)), key=lambda i:abs(i-middle))
        chosen = [i for i in phase['observed'] if i in possible]
        centre = min(chosen, key=lambda i:abs(i-middle)) if chosen else (possible[0] if possible else None)
        if centre is not None:
            by_window.append(list(dict.fromkeys([centre, min(possible), max(possible)])))
    representatives = [window[i] for i in range(3) for window in by_window if i < len(window)]
    stride = max(1, len(frames)//12)
    return list(dict.fromkeys([*representatives, *sorted(missing.intersection(range(0,len(frames),stride))),
                               *sorted(missing)]))[:budget]


def merge_supported(parent, candidate, start, end):
    """Fill only unobserved rows of the same instance on the same original clock."""
    a, b = parent['frames'], candidate['frames']
    if (parent['object_ids'] != candidate['object_ids'] or len(parent['object_ids']) != 1
            or parent['input_manifest_sha256'] != candidate['input_manifest_sha256']
            or [row['source_time_s'] for row in a] != [row['source_time_s'] for row in b]
            or not 0 <= start <= end < len(a)):
        raise ValueError('Object recovery requires the same instance, input version, interval and clock')
    value = deepcopy(parent)
    inserted = []
    for index in range(start,end+1):
        old, new = a[index]['object_estimates'], b[index]['object_estimates']
        if old or not new:
            continue
        if [item['object_id'] for item in new] != parent['object_ids']:
            raise ValueError('Attempted recovery changed the object instance')
        rigid_transform(new[0]['T_camera_object'])
        value['frames'][index] = deepcopy(b[index])
        inserted.append(index)
    value['pose_estimates'] = sum(bool(row['object_estimates']) for row in value['frames'])
    new_indices = set(inserted)
    seams = {i for i in inserted if i-1 not in new_indices or i+1 not in new_indices}
    value['repair_review_frames'] = sorted(set(value.get('repair_review_frames', [])) | {
        j for i in seams for j in (i-1,i,i+1) if 0 <= j < len(a)})
    return value, inserted


def mask_support(mesh, pose, camera, mask):
    from .fp_registration import outline

    rendered = outline(np.asarray(mesh.vertices),np.asarray(mesh.faces),pose,camera,mask.shape)
    intersection = int((mask & rendered).sum())
    return dict(visible_recall=intersection/max(1,int(mask.sum())),
                mask_iou=intersection/max(1,int((mask | rendered).sum())))


def read_mask_track(path, source_manifest, metric_path, metric, identity):
    from .segmentation import load_binary_mask

    path = Path(path)
    receipt = json.loads(path.read_text())
    if (receipt['schema']!='dex-recovery-masks-v1' or receipt['source_manifest_sha256']!=digest(source_manifest)
            or receipt['object_handle']!=identity or receipt['seed']['object_handle']!=identity):
        raise ValueError('Recovery masks belong to another source or instance')
    frames = metric['frames']
    loaded = {}
    for row in receipt['frames']:
        index = row['frame_index']
        if type(index) is not int or not 0<=index<len(frames) or index in loaded:
            raise ValueError('Invalid recovery mask frame')
        rgb = relative_file(metric_path.parent,frames[index]['rgb'])
        path_mask = relative_file(path.parent,row['mask'])
        if digest(rgb)!=row['rgb_sha256'] or digest(path_mask)!=row['mask_sha256']:
            raise ValueError('Recovery mask bytes or RGB binding changed')
        width,height = (metric['camera'][key] for key in ('width','height'))
        mask = load_binary_mask(path_mask,width,height)
        if row.get('pixels')!=int(mask.sum()):
            raise ValueError('Recovery mask population changed')
        loaded[index] = dict(mask=mask,path=path_mask,origin_frame=receipt.get('origin_frame'),
            provenance=dict(
            receipt['seed'],source='estimated',input_rgb_sha256=row['rgb_sha256'],
            mask_sha256=row['mask_sha256'],recovery_method=row.get('method','sam_video_candidate'),
            recovery_masks_sha256=digest(path)))
    return loaded


def run_recovery(estimator, metric_path, parent, case, checkpoint, *, candidates, supported_anchors,
                 output, hands=None, tracking_view=None):
    """Run a bounded search with the already initialized object worker."""
    from .foundationpose_adapter import estimate_sequence
    from .fp_registration import rotation_difference

    value = parent
    phases = case.get('recovery_phases', [])
    masks = {i: row['mask'] for i,row in candidates.items()}
    observed_seeds={i for i,row in candidates.items() if row['provenance'].get('recovery_method') is None}
    tried = {parent['seed_frame_index']}
    attempts = []
    oid = parent['object_ids'][0]
    approved = {}

    def attempt(index, start, end, phase_id, *, anchor=None, rgb_only=False, review_only=False):
        phase = next((p for p in phases if p['id']==phase_id), None)
        if phase is not None:
            start,end=max(start,phase['start']),min(end,phase['end'])
        if rgb_only and not review_only and any(row['seed_frame']==index and row['rgb_only']
                and row.get('admitted',True)
                and row['range'][0]<=start<=end<=row['range'][1] for row in attempts):
            return value
        row = candidates[index]
        operation = (dict(phase_id=phase_id,frame_range=[phase['start'],phase['end']],
                          task_card_sha256=phase['task_card_sha256'],evidence_frames=phase['observed'])
                     if phase is not None else None)
        result = estimate_sequence(estimator,metric_path,oid,row['path'].name,row['provenance'],
            checkpoint,output=None,mask_root=row['path'].parent,seed_index=index,
            compare_seed=True,short_window=True,operation=operation,hands=hands,
            recovery=dict(interval=(start,end),anchor=anchor,rgb_only=rgb_only,masks=masks),tracking_view=tracking_view)
        proposal = result['frames']
        conflicts = []
        for i in range(start,end+1):
            old, new = value['frames'][i]['object_estimates'], proposal[i]['object_estimates']
            if old and new:
                a,b = (np.asarray(row[0]['T_camera_object']) for row in (old,new))
                scale = max(float(np.linalg.norm(estimator.mesh_ori.extents)),.02)
                if rotation_difference(a[:3,:3],b[:3,:3])>25 or np.linalg.norm(a[:3,3]-b[:3,3])>.25*scale:
                    conflicts.append(i)
        admitted=not conflicts and not review_only
        if not admitted:
            patched, added = value, []
        else:
            patched, added = merge_supported(value,result,start,end)
        key = f'ATTEMPT_{len(attempts):02d}.json'
        from agent_retarget.common import dump
        dump(output/key,result)
        attempts.append(dict(seed_frame=index,phase_id=phase_id,range=[start,end],rgb_only=rgb_only,
                             window=result['short_window_preflight'],
                             recovery_advice=short_window_recovery_advice(result['short_window_preflight']),
                             proposal=key,sha256=digest(output/key),
                             seed_mask=dict(path=str(row['path'].resolve()),sha256=row['provenance'].get('mask_sha256')),
                             added=added,overlap_conflicts=conflicts,admitted=admitted,
                             candidate_frames=[i for i in range(start,end+1) if proposal[i]['object_estimates']]))
        if admitted and proposal[index]['object_estimates']:
            approved[index] = proposal[index]['object_estimates'][0]
        return patched

    for index, anchor in supported_anchors.items():
        gap = next(((a,b) for a,b in gaps(value['frames']) if a<=index<=b),None)
        if gap is None or index not in candidates:
            continue
        first,last = gap
        phase = next((p['id'] for p in reversed(phases) if p['start']<=index<=p['end']),None)
        value = attempt(index,max(0,first-1),min(last+1,len(value['frames'])-1),
                        phase,anchor=anchor,rgb_only=True)
        tried.add(index)

    for _ in range(0 if case.get('rgb_preferred') else case.get('max_recovery_seeds',6)):
        chosen = select_anchor(value['frames'],masks,phases,tried,parent['seed_frame_index'],observed_seeds)
        if chosen is None:
            break
        index, first, last, phase = chosen
        tried.add(index)
        start,end = max(0,first-1),min(len(value['frames'])-1,last+1)
        value = attempt(index,start,end,phase)
        if index in approved and any(not row['object_estimates'] for row in value['frames'][first:last+1]):
            row = approved[index]
            value = attempt(index,start,end,phase,anchor=dict(row,method=row['estimate_authority']),rgb_only=True)

    template_reviews=[]
    if case.get('rgb_template_recovery') and gaps(value['frames']):
        from .rgb_pose_refinement import template_seeds
        from .rgbd_contract import load_manifest

        manifest=load_manifest(metric_path)
        direct={i:masks[i] for i in observed_seeds if i not in approved and masks[i].any()}
        examined=set()
        for _ in range(min(2,len(direct))):
            choice=select_anchor(value['frames'],direct,phases,examined,parent['seed_frame_index'],observed_seeds)
            if choice is None:
                break
            index,start,end,phase_id=choice
            examined.add(index)
            phase=next((row for row in phases if row['id']==phase_id),None)
            if phase:
                start,end=max(start,phase['start']),min(end,phase['end'])
            try:
                mask=tracking_view.from_original_mask(index,masks[index]) if tracking_view else masks[index]
                k=tracking_view.K if tracking_view else intrinsics_at(manifest,index)
                hypotheses=template_seeds(estimator.mesh_ori,mask,k)
            except ValueError as exc:
                template_reviews.append(dict(frame=index,phase_id=phase_id,status=str(exc),hypotheses=[]))
                continue
            peers=[i for i in range(max(start,index-2),min(end,index+2)+1) if i!=index and i in masks]
            review=dict(frame=index,phase_id=phase_id,hypotheses=hypotheses,independent_mask_frames=peers,
                        status='needs_material_landmarks_or_new_view')
            template_reviews.append(review)
            if peers:
                for row in hypotheses[:3]:
                    if row['mask_iou']<.55:
                        continue
                    # A pose can match consecutive masks while remaining far off the
                    # support. Keep this proposal separate until material/scene review.
                    attempt(index,max(start,index-2),min(end,index+2),phase_id,
                            anchor=dict(row,method='rgb_template_pnp_ransac'),rgb_only=True,review_only=True)
                    row.update(propagation_proposal=attempts[-1]['proposal'],
                               propagation_frames=attempts[-1]['candidate_frames'])

    # From a trusted endpoint try image-only propagation into its neighbouring gap.
    for first,last in gaps(value['frames'])[:case.get('max_recovery_seeds',6)]:
        for index in (first-1,last+1):
            if index not in candidates or not 0<=index<len(value['frames']):
                continue
            rows = value['frames'][index]['object_estimates']
            if not rows or not any(i in masks for i in (index-1,index+1) if first<=i<=last):
                continue
            row = rows[0]
            phase = next((p['id'] for p in reversed(phases) if p['start']<=index<=p['end']),None)
            value = attempt(index,max(0,first-1),min(len(value['frames'])-1,last+1),phase,
                            anchor=dict(row,method=row.get('estimate_authority','retained_object_anchor')),rgb_only=True)
    remaining=gaps(value['frames'])
    next_evidence=[]
    for start,end in remaining:
        spans=[(max(start,p['start']),min(end,p['end']),p['id'],p['observed'])
               for p in phases if p['start']<=end and p['end']>=start]
        for first,last,phase_id,observed in spans or [(start,end,None,[])]:
            visible=[i for i in range(first,last+1) if i not in tried and i in masks]
            indices=[i for i in observed if first<=i<=last and i not in tried]
            if visible:
                indices=[visible[0],*indices,visible[-1]]
            next_evidence.append(dict(frame_range=[first,last],phase_id=phase_id,
                                      inspect_frames=list(dict.fromkeys(indices or [(first+last)//2]))[:3]))
    summary = dict(attempts=attempts,unresolved_intervals=remaining,next_evidence=next_evidence,
                   rgb_template_reviews=template_reviews,
                   preserved_pose_count=sum(bool(f['object_estimates']) for f in parent['frames']))
    return value,summary
