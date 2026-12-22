"""Supplement the native USDCraft image/specification with attributed scale evidence.

No private evaluation data, guessed metre values, or substitute generation loop.
All coordinates describe the original, unresized source pixel grid.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agent_retarget.common import digest
from agent_retarget.rgbd import observations
from agent_retarget.rgbd.rgbd_contract import relative_file

POLICY = 'native_generation_scene_context_v3'


def bind(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=digest(path))


def scale_context(source_path, metric_path, selections, outlines, limitations, rotation, calibrated_map=None):
    """Read the actual bound current camera/depth, retaining its stated authority."""
    source_path, metric_path = Path(source_path), Path(metric_path)
    source, metric = observations.load(source_path), observations.load(metric_path)
    camera = metric['camera']
    if (camera['width'], camera['height']) != (source['camera']['width'], source['camera']['height']):
        raise ValueError('Calibration is not on the original pixel grid')
    w, h = camera['width'], camera['height']
    frames = sorted({row['frame_index'] for row in [*selections, *outlines]})
    if not str(limitations).strip():
        raise ValueError('State the available scale references and any missing evidence')
    if len({(r['frame_index'], r['label'], r['role']) for r in outlines}) != len(outlines):
        raise ValueError('Use distinct named contours per frame and role')
    map_context = None
    mapping = None
    if calibrated_map:
        from agent_retarget.rgbd.visual_support import RGBMap
        if bind(calibrated_map['path']) != calibrated_map:
            raise ValueError('Calibrated camera-map receipt changed')
        mapping = RGBMap(source_path,calibrated_map['path'])
        record = mapping.record
        map_context = dict(receipt=calibrated_map, pixel_grid=record['pixel_grid'],
            K_rectified_px=mapping.K.tolist(), rectified_size_px=mapping.size.tolist(),
            scale_source=record.get('scale_source'), scale_m_per_map_unit=record.get('scale_m_per_unit'),
            scale_holdout_relative_error=record.get('scale_holdout_relative_error'),
            interpretation='Attributed RGB-derived map; camera positions already use map scale. '
                           'Do not apply scale twice or claim sensor ground truth.')
        if transform := record.get('pixel_transform_binding'):
            # RGBMap verifies exact dense transform; expose the compact lens calibration
            # so the native author can project directly into the actual raw source grid.
            mapping.source_pixel_map
            with np.load(transform['path'],allow_pickle=False) as lens:
                if {'original_camera_matrix','original_distortion'}<=set(lens.files):
                    map_context.update(raw_lens_model='opencv_fisheye',
                        K_raw_px=lens['original_camera_matrix'].tolist(),
                        D_raw=lens['original_distortion'].tolist())
    calibrated = []
    references = []
    for i in frames:
        original, frame = source['frames'][i], metric['frames'][i]
        rgb = bind(relative_file(source_path.parent, original['rgb']))
        metric_rgb = bind(relative_file(metric_path.parent, frame['rgb']))
        if (original['source_time_s'] != frame['source_time_s']
                or rgb['sha256'] != metric_rgb['sha256']):
            raise ValueError('Calibration is not bound to the requested source frame')
        K = frame.get('intrinsics', camera.get('intrinsics'))
        authority = frame.get('calibration_source', camera.get('calibration_source'))
        row = dict(frame_index=i, source_time_s=original['source_time_s'], rgb=rgb,
                   intrinsics=K, calibration_source=authority,
                   T_world_camera=camera.get('T_world_camera'),
                   extrinsic_source=camera.get('extrinsic_source', authority)
                   if 'T_world_camera' in camera else None)
        if mapping is not None:
            row['mapped_T_world_camera']=mapping.poses[i].tolist()
            row['mapped_camera_pose_authority']='RGB-derived attributed camera map'
        info = observations.depth_info(metric, i)
        depth = None
        if info is not None:
            depth_path = relative_file(metric_path.parent, info['file'])
            row['registered_depth'] = dict(source=info['source'], time_s=info['time_s'],
                scale_m_per_unit=info['scale_m_per_unit'], file=bind(depth_path))
            _, depth = observations.read_frame(metric_path, metric, i)
        for outline in [r for r in outlines if r['frame_index'] == i]:
            xy = np.asarray(outline['polygon'], dtype=float)
            if (not 3 <= len(xy) <= 48 or xy.shape[1:] != (2,) or not np.isfinite(xy).all()
                    or np.any(xy < 0) or np.any(xy > 1)
                    or abs(np.dot(xy[:,0],np.roll(xy[:,1],1)) -
                           np.dot(xy[:,1],np.roll(xy[:,0],1))) < 1e-8):
                raise ValueError('Choose a non-degenerate source outline in normalized raw pixels')
            record = dict(outline, source_time_s=original['source_time_s'], rgb=rgb,
                          contour_extent_px=(np.ptp(xy,axis=0)*[w,h]).tolist())
            if depth is not None:
                # Inspect interior samples only; depth at mixed boundaries is not a size anchor.
                mask = Image.new('L',(w,h))
                ImageDraw.Draw(mask).polygon([tuple(p*[w-1,h-1]) for p in xy], fill=255)
                from PIL import ImageFilter
                interior = np.asarray(mask.filter(ImageFilter.MinFilter(3)))>0
                valid = depth[interior & np.isfinite(depth) & (depth>0)]
                record['depth_samples'] = dict(source=info['source'], valid_count=int(len(valid)),
                    interior_count=int(interior.sum()), z_m_p10_p50_p90=np.quantile(valid,[.1,.5,.9]).tolist()
                    if len(valid) else None,
                    interpretation='Visible surface depth, not full object dimension or hidden geometry')
            references.append(record)
        calibrated.append(row)
    # Declared, identity-bound metric meshes may be scale anchors; never infer a match by name.
    known = []
    requested_ids = {r['label'] for r in outlines if r['role']=='reference_object'}
    for asset in metric.get('object_assets', []):
        if asset['object_id'] not in requested_ids:
            continue
        import trimesh
        mesh_path = relative_file(metric_path.parent, asset['mesh'])
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        if np.isfinite(mesh.extents).all() and np.all(mesh.extents>0):
            known.append(dict(object_id=asset['object_id'], authority=asset['source'],
                              extents_m=mesh.extents.tolist(), mesh=bind(mesh_path)))
    raw_panel = Image.new('L',(w,h)).rotate(-rotation,expand=True)
    raw_panel.thumbnail((1152,1152),Image.Resampling.LANCZOS)
    panel_x, panel_y = 12+(1152-raw_panel.width)//2,34+(1152-raw_panel.height)//2
    primary_panel = dict(frame_index=selections[0]['frame_index'],
        sheet_xywh=[panel_x,panel_y,raw_panel.width,raw_panel.height],
        mapping='Rotate original clockwise by display_clockwise_degrees, then scale to panel width and height.')
    return dict(schema=POLICY, metric_manifest=bind(metric_path), primary_panel=primary_panel,
        original_size_px=[w,h], display_clockwise_degrees=rotation,
        normalized_polygon_convention='raw RGB x/width,y/height; before display rotation',
        frames=calibrated, reference_outlines=references, known_mesh_extents=known,
        limitations=limitations, calibrated_camera_map=map_context,
        metric_scale_status='requires anchored fit' if known or (map_context and map_context['scale_m_per_map_unit'] is not None) or any(
            r.get('depth_samples',{}).get('valid_count',0)>0 for r in references)
        else 'absolute scale not established; intrinsics alone do not determine it')


def reference_image(selections, context):
    """Native single inspiration image: complete scene first, supplementary annotated views.

    Preserve unmarked original pixels up to display rotation/resampling; distinguish
    independent panels so they cannot be mistaken for one camera image.
    """
    rotation=context['display_clockwise_degrees']
    from collections import Counter

    primary=selections[0]
    context_frames=list(dict.fromkeys([primary['frame_index'],*(r['frame_index'] for r in context['reference_outlines'])]))
    source_rows={r['frame_index']:r for r in context['frames']}
    # Keep a source raster only until its last panel. Draw on a private copy.
    panel_sources = [primary, *(source_rows[i] for i in context_frames), *selections[:3]]
    remaining = Counter(row['rgb']['path'] for row in panel_sources)
    decoded = {}

    def raw(row):
        path = row['rgb']['path']
        original = decoded.get(path)
        if original is None:
            with Image.open(path) as image:
                original = image.convert('RGB')
        remaining[path] -= 1
        if remaining[path]:
            decoded[path] = original
            return original.copy()
        decoded.pop(path, None)
        return original

    def orient(image,max_size):
        image=image.rotate(-rotation,expand=True)
        image.thumbnail(max_size,Image.Resampling.LANCZOS)
        return image
    # Full scene receives the largest panel. Annotated companion preserves all scene context.
    full=orient(raw(primary),(1152,1152))
    panels=[('F%d | full source (unmarked)'%primary['frame_index'], full, 'main')]
    for i in context_frames:
        annotated=raw(source_rows[i]);w,h=annotated.size;draw=ImageDraw.Draw(annotated)
        for crop in [c for c in selections if c['frame_index']==i][:1]:
            x0,y0,x1,y1=crop['box_xyxy']
            draw.rectangle((x0*w,y0*h,x1*w,y1*h), outline='#ffdd22', width=max(2,w//250))
        for n,row in enumerate(context['reference_outlines']):
            if row['frame_index']!=i:continue
            pts=[(x*(w-1),y*(h-1)) for x,y in row['polygon']]
            color='#ff8a34' if row['role']=='target_part' else '#40e1ef'
            draw.line([*pts,pts[0]],fill=color,width=max(2,w//250))
            draw.text(pts[0],str(n+1),fill=color,stroke_width=1,stroke_fill='black')
        panels.append((f'F{i} | source outlines numbered in brief',orient(annotated,(600,420)),'context'))
    from math import ceil
    for selection in selections[:3]:
        image=raw(selection);w,h=image.size;x0,y0,x1,y1=selection['box_xyxy']
        detail=image.crop((int(x0*w),int(y0*h),ceil(x1*w),ceil(y1*h)))
        panels.append((f'F{selection["frame_index"]} | enlarged detail; independent scale',
                       orient(detail,(600,330)),'detail'))
    side=panels[1:]
    # Bound the display size; raw original frame remains separately bound for exact projection.
    side_cols=2 if len(side)>3 else 1
    side_rows=(len(side)+side_cols-1)//side_cols
    cell_h=min(430,max(180,1190//side_rows))
    canvas=Image.new('RGB',(1176+620*side_cols,max(1190,side_rows*cell_h+12)),(25,29,35))
    pen=ImageDraw.Draw(canvas)
    pen.text((12,10),panels[0][0],fill='white')
    canvas.paste(full,(12+(1152-full.width)//2,34+(1152-full.height)//2))
    for n,(label,image,kind) in enumerate(side):
        col=n//side_rows;row=n%side_rows;x=1176+620*col;y=12+row*cell_h
        pen.text((x+8,y),label,fill='white')
        if kind=='detail':
            factor=min(600/image.width,(cell_h-24)/image.height)
            image=image.resize((max(1,round(image.width*factor)),max(1,round(image.height*factor))),
                               Image.Resampling.LANCZOS)
        else:
            image.thumbnail((600,cell_h-24),Image.Resampling.LANCZOS)
        canvas.paste(image,(x+8+(600-image.width)//2,y+20+(cell_h-24-image.height)//2))
    return canvas
