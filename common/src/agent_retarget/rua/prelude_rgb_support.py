"""Expose camera-registered RGB support evidence to the Prelude agent."""
import os
from pathlib import Path
import tempfile

from agent_retarget.common import digest, dump
from agent_retarget.rgbd.rgbd_contract import relative_file
from agent_retarget.rgbd.visual_support import RGBMap, fit

from .observe import obj
from .prelude import OBJECT, POINT, REGION, TEXT, _bind, _read, _verified
from .program import Tool, ToolFeedbackError


def patch_schema():
    edge_view = obj(dict(frame_index=dict(type='integer',minimum=0),
                         points=dict(type='array',minItems=2,maxItems=12,items=POINT)))
    edge_track = obj(dict(views=dict(type='array',minItems=2,maxItems=6,items=edge_view)))
    patch=obj(dict(regions=dict(type='array',items=REGION,minItems=2,maxItems=8),evidence=TEXT,
                   outline=dict(type='array',items=REGION,minItems=2,maxItems=6),
                   edge_tracks=dict(type='array',minItems=3,maxItems=12,items=edge_track,
                       description='Visible edges in cyclic boundary order. For each edge, mark points along '
                       'the same actual static edge in distinct received frames. Last view is held out.'),
                   normal_prior=dict(enum=['world_up']),
                   feature_source=dict(enum=['continuous_rgb', 'multiview_outline']),
                   landmarks=dict(type='array',minItems=8,maxItems=20,
                       description='One nested array per static material point. Each point needs observations '
                       'in 3–6 distinct received rectified frames, with xy normalized to that frame.',
                       items=dict(type='array',minItems=3,maxItems=6,
                       items=obj(dict(frame_index=dict(type='integer'),xy=POINT))))))
    patch['required']=['regions','evidence']
    return patch


def retain_calibrated_support(source, folder, images):
    """Keep every verified scene-evidence leaf beside the handoff scene."""
    sources = {name: (relative_file(source, name), digest(source/name))
               for name in ('SCENE.json', 'RGB_SUPPORT_CHECK.json', 'OVERLAYS.json')}
    for item in images:
        name = item['path']
        if not isinstance(name, str) or Path(name).name != name or name in sources:
            raise ToolFeedbackError('Review projections must use distinct filenames within the support folder')
        original = relative_file(source, name)
        sources[name] = (original, item['sha256'])
    verified = {name: (_verified(dict(path=original, sha256=expected)), expected)
                for name, (original, expected) in sources.items()}
    folder.mkdir(exist_ok=True, parents=True)
    for name, (original, expected) in verified.items():
        target = folder/name
        if target.exists():
            if digest(target) != expected:
                raise ToolFeedbackError('The retained calibrated support candidate changed')
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, prefix=name+'.', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(original.read_bytes())
            if digest(temporary) != expected:
                raise ToolFeedbackError('The source calibrated support candidate changed during staging')
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def support_tools(state, *, mapping=None):
    bound = state.perception.plan.get('rgb_support_map')
    if not bound:
        return []
    mapping = mapping or RGBMap(state.manifest,_verified(bound))

    def calibrated_candidate():
        binding = state.perception.plan.get('calibrated_support_scene')
        if not binding:
            return None
        from agent_retarget.rgbd.scene_geometry import validate_scene

        source = _verified(binding)
        scene = validate_scene(source)
        metric = state.perception.metric_manifest()
        if scene['input_sha256'].get(str(metric.resolve())) != digest(metric):
            return dict(status='stale', action='Request a support fit for the current metric input')
        images = _read(source.parent/'OVERLAYS.json')
        key = state._record('calibrated_rgb_support',dict(scene=binding,metric=_bind(metric)))
        folder = state.root/'supports'/key
        retain_calibrated_support(source.parent, folder, images)
        records = []
        for item in images:
            path = folder/item['path']
            index = item['frame_index']
            row = dict(image_handle=f'support_{key[:16]}_{index}',image_sha256=item['sha256'],frame_index=index,
                       kind='calibrated_stereo_support_projection',source_time_s=float(mapping.times[index]))
            state._publish_image(path,row)
            records.append(row)
        return dict(scene_candidate=key,review_images=records,
                    patch_checks=_read(folder/'RGB_SUPPORT_CHECK.json')['patch_checks'],
                    action='Compare the projected finite supports with source. Select this candidate only if they match.')

    def inspect(indices, reason):
        records = []
        for frame in indices:
            if not 0<=frame<len(mapping.times):
                raise ToolFeedbackError('Choose a frame on the original source clock')
            path = mapping.image(frame)
            row = dict(image_handle=f'rectified_rgb_{frame:06d}',image_sha256=digest(path),frame_index=frame,
                       source_time_s=float(mapping.times[frame]),kind='calibrated_rgb_of_original_frame')
            state._publish_image(path,row)
            records.append(row)
        result = dict(images=records,coordinates='Use these rectified pixels for fit_rgb_support. Same source clock.',
                      reprojection_error_px=mapping.reprojection['mean_px'],
                      retained_observation_reprojection=mapping.reprojection,
                      scale_quantiles=mapping.record['scale_quantiles'],
                      rectified_camera=dict(image_width_height_px=mapping.size.tolist(),
                          intrinsics_px=mapping.K.tolist(),
                          frame_to_first_optical_camera=[
                              dict(frame_index=index,matrix=mapping.poses[index].tolist()) for index in indices],
                          authority='Verified RGB camera map on the returned pixel grid and original source clock'))
        if candidate:=calibrated_candidate():
            result['calibrated_support_candidate']=candidate
        return result

    def propose(patches, reason):
        frames={row['frame_index'] for patch in patches for row in patch['regions']}
        frames.update(row['frame_index'] for patch in patches for track in patch.get('landmarks',()) for row in track)
        frames.update(row['frame_index'] for patch in patches for row in patch.get('outline',()))
        frames.update(view['frame_index'] for patch in patches for edge in patch.get('edge_tracks',())
                      for view in edge['views'])
        if not {f'rectified_rgb_{frame:06d}' for frame in frames}<=state.received_handles:
            raise ToolFeedbackError('Inspect the rectified image handles before choosing normalized regions')
        metric,gravity=state.perception.metric_manifest(),state.perception.gravity_path()
        key=state._record('rgb_support',dict(map=bound,metric=_bind(metric),gravity=_bind(gravity),patches=patches,reason=reason))
        folder=state.root/'supports'/key
        if not (folder/'OVERLAYS.json').is_file():
            try:
                fit(mapping,metric,gravity,patches,folder)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
        result=_read(folder/'RGB_SUPPORT_CHECK.json')
        overlays=[]
        for image in _read(folder/'OVERLAYS.json'):
            path=_verified(dict(path=folder/image['path'],sha256=image['sha256']))
            index=image['frame_index']
            row=dict(image_handle=f'support_{key[:16]}_{index}',image_sha256=image['sha256'],frame_index=index,
                     kind='calibrated_rgb_support_projection',source_time_s=float(mapping.times[index]))
            state._publish_image(path,row)
            overlays.append(row)
        return dict(scene_candidate=key,review_images=overlays,**result)

    def outline_review(folder, key, support, frames):
        from PIL import Image, ImageDraw

        overlays=[]
        for frame in sorted(frames):
            image_path=folder/f'overlay_{frame:06d}.jpg'
            if not image_path.is_file():
                with Image.open(mapping.image(frame)) as raw:
                    image=raw.convert('RGB')
                draw=ImageDraw.Draw(image)
                points,visible=mapping.project(frame,support['vertices_camera_m'])
                if not visible.all():
                    raise ToolFeedbackError(f'Projected support behind the camera at F{frame}')
                outline=[tuple(p) for p in points]
                draw.line([*outline,outline[0]],fill=(255,183,0),width=3)
                image.save(image_path,quality=94)
            overlays.append(dict(frame_index=frame,path=image_path.name,sha256=digest(image_path)))
        dump(folder/'OVERLAYS.json',overlays)
        records=[]
        for row in overlays:
            frame=row['frame_index']
            record=dict(image_handle=f'support_{key[:16]}_{frame}',image_sha256=row['sha256'],
                        frame_index=frame,kind='calibrated_rgb_support_projection',
                        source_time_s=float(mapping.times[frame]))
            state._publish_image(folder/row['path'],record)
            records.append(record)
        return dict(scene_candidate=key,review_images=records,
                    **_read(folder/'RGB_SUPPORT_CHECK.json'))

    def round_support(component_id, fit_views, holdout_views, physical_rim, reason, *,
                      parent=None, visual_style='plain', effective_working_scope=None):
        from agent_retarget.rgbd.rgb_support_proxy import rebuild_round_support

        views=fit_views+holdout_views
        frames={v['frame_index'] for v in views}
        if not {f'rectified_rgb_{frame:06d}' for frame in frames}<=state.received_handles:
            raise ToolFeedbackError('Receive the rectified source views before marking the outer rim')
        if parent is None:
            parent = state.scene_path()
        recipe=dict(component_id=component_id,fit_views=fit_views,holdout_views=holdout_views,
                    visual_style=visual_style,fit_policy='visible_contour',reason=reason)
        if effective_working_scope is not None:
            recipe['effective_working_scope']=effective_working_scope
        if physical_rim is not None:
            recipe['physical_rim']=physical_rim
        key=state._record('round_working_support',dict(parent=_bind(parent),recipe=recipe))
        folder=state.root/'supports'/key
        recipe_path=state.root/f'round_support_recipe_{key}.json'
        if not recipe_path.exists():
            dump(recipe_path,recipe)
        try:
            if not (folder/'SCENE.json').is_file():
                rebuild_round_support(parent,recipe_path,folder)
            scene=_read(folder/'SCENE.json')
            support=next(r for r in scene['supports'] if r['component_id']==component_id)
        except (ValueError,StopIteration) as exc:
            raise ToolFeedbackError('Select a current calibrated round working surface and cite distinct fit and holdout views: '+str(exc)) from exc
        result = outline_review(folder,key,support,frames)
        return dict(result,physical_rim=support['round_profile'].get('physical_rim'))

    def rectangular_support(component_id, fit_edges, holdout_edges, reason, *, parent=None):
        from agent_retarget.rgbd.rectangular_support import rebuild_scene

        frames = {edge['frame_index'] for edge in fit_edges + holdout_edges}
        if not {f'rectified_rgb_{frame:06d}' for frame in frames} <= state.received_handles:
            raise ToolFeedbackError('Receive the rectified source views before marking the actual tabletop edges')
        if parent is None:
            parent = state.scene_path()
        recipe = dict(component_id=component_id, fit_edges=[dict(row) for row in fit_edges],
                      holdout_edges=[dict(row) for row in holdout_edges], reason=reason)
        key = state._record('rectangular_working_support', dict(parent=_bind(parent),recipe=recipe))
        folder = state.root/'supports'/key
        recipe_path = state.root/f'rectangular_support_recipe_{key}.json'
        if not recipe_path.exists():
            for edge in recipe['fit_edges'] + recipe['holdout_edges']:
                edge['image_sha256'] = digest(mapping.image(edge['frame_index']))
            dump(recipe_path,recipe)
        try:
            if not (folder/'SCENE.json').is_file():
                rebuild_scene(parent,recipe_path,folder)
            support = next(r for r in _read(folder/'SCENE.json')['supports'] if r['component_id']==component_id)
        except (ValueError, StopIteration, IndexError) as exc:
            raise ToolFeedbackError('Use the same stationary support and distinct visible edge views: '+str(exc)) from exc
        return outline_review(folder,key,support,frames)

    pixel=dict(type='number',minimum=0)
    round_view=obj(dict(frame_index=dict(type='integer',minimum=0),observed_points=dict(
        type='array',minItems=5,maxItems=30,items=dict(type='array',minItems=2,maxItems=2,items=pixel))))
    views_schema=dict(type='array',minItems=2,maxItems=6,items=round_view)
    lip=obj(dict(width_m=dict(type='number',exclusiveMinimum=0),height_m=dict(type='number',exclusiveMinimum=0),
                 authority=TEXT))

    round_arguments = obj(dict(component_id=TEXT,fit_views=views_schema,holdout_views=views_schema,
        physical_rim=dict(anyOf=[lip,{'type':'null'}]),reason=TEXT,
        visual_style=dict(enum=['plain','light_concentric']),
        effective_working_scope=obj(dict(retained_components=dict(type='array',minItems=1,uniqueItems=True,items=TEXT),
                                         reason=TEXT))))
    for name in ('visual_style','effective_working_scope'):
        round_arguments['required'].remove(name)

    edge = obj(dict(frame_index=dict(type='integer',minimum=0), side=dict(enum=['left','right','near','far']),
        pixels_xy=dict(type='array',minItems=2,maxItems=24,items=dict(type='array',minItems=2,maxItems=2,items=pixel))))
    edges_schema = dict(type='array',minItems=2,maxItems=32,items=edge)
    rectangular_arguments = obj(dict(component_id=TEXT,fit_edges=edges_schema,holdout_edges=edges_schema,reason=TEXT))

    return [Tool('inspect_rectified_rgb','Request original-clock RGB corrected only for lens distortion. Images arrive on the next turn. Supports feature-based scene fitting without selecting depth.',
                 inspect,obj(dict(indices=dict(type='array',minItems=1,maxItems=6,uniqueItems=True,items=dict(type='integer')),reason=TEXT)),OBJECT),
            Tool('fit_rgb_support','Choose received rectified RGB regions for a stationary surface. Fit with sparse tracks, repeated landmarks or feature_source continuous_rgb (regions 4–45 frames apart). Landmarks are 8–20 distinct material points, each a list of 3–6 {frame_index, xy} observations of that same point. For an observed level surface use normal_prior world_up. If texture cannot be followed, multiview_outline with world_up fits the level from at least four distinct complete boundary views, five visible points each; put the independent two views last. If different views hide different portions of the same footprint, use edge_tracks on a measured plane. Trace visible pixels along each actual static edge in cyclic order, using a separate last view per edge for validation. Inspect held-out errors and all overlays before selection.',
                 propose,obj(dict(patches=dict(type='array',minItems=1,maxItems=8,items=patch_schema()),reason=TEXT)),OBJECT),
            Tool('fit_round_working_support',
                 'Refine a selected round working support from pixel marks on actual rectified source images. '
                 'Use separate fit and held-out outer-rim observations. Set physical_rim to null for a flat plate '
                 'or give evidence-attributed metric width and height when the raised rim affects containment. '
                 'Use light_concentric when supported by visible finish. When only the dish or round platform matters, '
                 'use effective_working_scope to retain the required components and explain any omissions from the '
                 'source task. Keep both surfaces whenever the source shows a support transfer. '
                 'Review the rendered projections and select this revision before handoff.',
                 round_support,round_arguments,OBJECT),
            Tool('fit_rectangular_working_support',
                 'Fit four physical sides of a rectangular working support on its retained metric plane. '
                 'Use consistent side identities, actual visible edge pixels in two or more received source views, '
                 'and at least two other views to check the fit. Omit occluded edges from holdout marks. '
                 'Inspect the reprojection before selecting the revised scene.',
                 rectangular_support,rectangular_arguments,OBJECT)]


def tools(state):
    bound=state.perception.plan.get('rgb_support_map')
    if not bound:
        return []
    from .prelude_rgb_object import tools as object_tools
    from .prelude_context_placement import tools as context_tools
    mapping=RGBMap(state.manifest,_verified(bound))
    return [*object_tools(state,mapping),*support_tools(state,mapping=mapping),
            *context_tools(state,mapping)]
