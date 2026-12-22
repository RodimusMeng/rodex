"""Independent material and finite-support checks for retained FP hypotheses."""

import numpy as np

from .fp_registration import rotation_difference
from .rgb_pose_refinement import refine_window
from .visual_object import clearance_over_support


def registration_candidates(track):
    """Read the hypotheses the worker actually produced, including old receipts."""
    review=track.get('seed_orientation_review') or {}
    alternatives=review.get('window_hypotheses') or [
        review.get(key) for key in ('initial_fp','best_image','best_distinct_orientation')]
    return [row for row in alternatives if row is not None]


def window_measurements(mesh, camera, track, evidence, support, *, material_surface=False):
    rows=[]
    for frame,points,pixels in evidence:
        pose=track[frame]
        mesh_world=mesh.vertices@pose[:3,:3].T+pose[:3,3]
        predicted,visible=camera.project(frame,points@pose[:3,:3].T+pose[:3,3])
        span=float(np.max(np.linalg.norm(pixels[:,None]-pixels[None,:],axis=2)))
        clearance=clearance_over_support(mesh_world,support) if support is not None else None
        local=np.linalg.inv(camera.poses[frame])@pose
        errors=np.linalg.norm(predicted-pixels,axis=1) if visible.all() and span>=4 else None
        hidden=[]
        if material_surface and errors is not None:
            from .fp_tracking_evidence import surface_anchors

            k=camera.intrinsics(frame) if hasattr(camera,'intrinsics') else camera.K
            hits=surface_anchors(mesh,local,k,predicted)
            tolerance=max(.0005,.02*np.linalg.norm(mesh.extents))
            hidden=np.flatnonzero(~(np.linalg.norm(hits-points,axis=1)<=tolerance)).tolist()
        size_ratio=None
        if errors is not None:
            estimate=float(np.max(np.linalg.norm(predicted[:,None]-predicted[None,:],axis=2)))
            size_ratio=span/estimate if estimate>0 else None
        rows.append(dict(frame_index=frame,material_error_px=errors.tolist() if errors is not None else None,
                         error_in_observed_spans=(errors/span).tolist() if errors is not None else None,
                         observed_material_span_px=span,observed_to_projected_material_span_ratio=size_ratio,
                         self_occluded_material_indices=hidden,
                         support_clearance_m=clearance,object_camera_z_m=float(local[2,3])))
    return rows


def review_seed_window(mesh,camera,keyframes,observed,checks,proposals, *, stationary, support=None,
                       material_surface=True):
    """Compare untouched FP, translation-only and rigid short-window fits.

    Training selects the basin. Withheld source points and every supported
    frame's footprint independently qualify the proposal. A ratio at the
    support-constrained range is a scale warning, not an asset scale estimate.
    """
    frames=[row['frame_index'] for row in keyframes]
    fitting=[(frame,*row) for frame,row in zip(frames,observed,strict=True)]
    check_indices={frame for frame,_,_ in checks}
    if (len(frames)<2 or frames!=sorted(set(frames)) or any(f in check_indices for f in frames)
            or any(not any(a<i<b for i in check_indices) for a,b in zip(frames,frames[1:]) if b-a>1)
            or not checks or len(check_indices)!=len(checks) or not proposals):
        raise ValueError('Use distinct fitting frames, independent frames inside the window, and retained FP hypotheses')
    if any(not frames[0]<=frame<=frames[-1] for frame in check_indices):
        raise ValueError('Independent evidence must use the fitted short window')
    extent=float(np.linalg.norm(mesh.extents))
    clearance_tolerance=.15*extent
    spread_min=.06*extent

    def has_direction(groups):
        points=np.concatenate(groups) if stationary else None
        sets=[points] if stationary else groups
        return all(len(points)>=3 and np.linalg.svd(points-points.mean(axis=0),
                   compute_uv=False)[1]>=spread_min for points in sets)

    orientation_observable=(has_direction([points for points,_ in observed])
                            and has_direction([points for _,points,_ in checks]))

    def evidence_score(rows):
        return float(np.mean([np.mean(r['error_in_observed_spans']) if r['error_in_observed_spans'] is not None
                              else 2. for r in rows]))

    def worst_error(rows):
        return max(max(r['error_in_observed_spans']) if r['error_in_observed_spans'] is not None else 2.
                   for r in rows)

    def summarize(track):
        fitted=window_measurements(mesh,camera,track,fitting,support,material_surface=material_surface)
        reviewed=window_measurements(mesh,camera,track,checks,support,material_surface=material_surface)
        failed=[]
        if support is not None:
            for frame,p in track.items():
                gap=clearance_over_support(mesh.vertices@p[:3,:3].T+p[:3,3],support)
                if gap is None or abs(gap)>clearance_tolerance:
                    failed.append(frame)
        return dict(fit=fitted,independent=reviewed,fit_score=evidence_score(fitted),
                    independent_max_in_observed_spans=worst_error(reviewed),
                    self_occluded_fit_frames=[r['frame_index'] for r in fitted if r['self_occluded_material_indices']],
                    support_conflicts=failed)

    comparisons=[]
    basins=[]
    for row in proposals:
        seed=row['seed_frame']
        p=np.asarray(row['T_camera_object'],dtype=float)
        world=camera.poses[seed]@p
        starts=[world]*len(frames)
        raw={i:world for i in range(frames[0],frames[-1]+1)}
        comparison=dict(seed_frame=seed,fp_rank=row['fp_rank'],mask_iou=row.get('mask_iou'),
                        uses_image_extent=row.get('uses_image_extent',False),original=summarize(raw))
        for mode in ('translation_only','rigid'):
            track=refine_window(mesh,camera,keyframes,starts,observed,stationary=stationary,
                                support=support,translation_only=mode=='translation_only')
            comparison[mode]=summarize(track)
            comparison[mode]['rotation_change_deg']=max(rotation_difference(
                world[:3,:3], p[:3,:3]) for p in track.values())
            if mode=='rigid' and not any(comparison[mode][key] for key in ('support_conflicts','self_occluded_fit_frames')):
                basins.append((comparison[mode]['fit_score'],len(comparisons),track))
        comparisons.append(comparison)
    if not basins:
        state=('support_conflict' if all(r['rigid']['support_conflicts'] for r in comparisons)
               else 'material_visibility_conflict')
        return None,dict(state=state,comparisons=comparisons,
                         explanation='Check finite footprint, observed support state and whether the same picked surfaces are visible.')
    basins.sort(key=lambda row:row[0])
    score,winner,track=basins[0]
    selected=comparisons[winner]
    check_max=selected['rigid']['independent_max_in_observed_spans']
    fit_max=worst_error(selected['rigid']['fit'])
    rival=next((dict(candidate=index,fit_score=cost,relative_orientation_deg=max(
                    rotation_difference(track[i][:3,:3],other[i][:3,:3]) for i in frames))
                for cost,index,other in basins[1:] if cost-score<.05 and any(
                    rotation_difference(track[i][:3,:3],other[i][:3,:3])>=35 for i in frames)),None)
    # Preserve the stricter projected-extent limit at the caller. This test
    # uses the observed inter-landmark extent, independent of candidate size.
    hidden_in_review=any(row['self_occluded_material_indices'] for row in selected['rigid']['independent'])
    state=('independent_material_conflict' if hidden_in_review or max(fit_max,check_max)>.20
           else 'orientation_unresolved' if rival or not orientation_observable or not material_surface
           else 'material_supported')
    translation=selected['translation_only']
    ratios=[row['observed_to_projected_material_span_ratio'] for row in selected['rigid']['independent']]
    consistent_ratio=(all(r is not None for r in ratios) and
                      (min(ratios)>1.15 or max(ratios)<1./1.15))
    return track,dict(state=state,selected_candidate=winner,comparisons=comparisons,
                      competing_orientation=rival,fit_max_in_observed_spans=fit_max,
                      held_out_max_in_observed_spans=check_max,
                      noncollinear_material_evidence=orientation_observable,
                      mesh_surface_visibility_required=material_surface,
                      support_used=support is not None,support_tolerance_m=clearance_tolerance,
                      translation_only_explains_selected_basin=(
                          not translation['support_conflicts'] and worst_error(translation['fit'])<=.20
                          and translation['independent_max_in_observed_spans']<=.20
                          and not any(r['self_occluded_material_indices']
                                      for r in [*translation['fit'],*translation['independent']])),
                      consistent_material_span_mismatch_at_support=bool(consistent_ratio) if support is not None else None,
                      scale_authority=('check span ratios at the support-constrained range; mesh remains fixed'
                                       if support is not None else 'scale and camera range can trade off'),
                      same_frame_fp_projection_authority='registration frame only; other frames predict the initial world pose')
