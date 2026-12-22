"""Check finite support proxies against held-out original-clock RGB rays."""
import numpy as np


def _world_rays(mapping, frame, pixels):
    rotation=mapping.poses[frame,:3,:3]
    origin=mapping.poses[frame,:3,3]
    rays=np.c_[pixels,np.ones(len(pixels))] @ np.linalg.inv(mapping.K).T @ rotation.T
    return origin,rays


def plane_points(mapping, frame, pixels, normal, offset):
    origin,rays=_world_rays(mapping,frame,np.asarray(pixels))
    scale=(offset-origin@normal)/(rays@normal)
    if not np.all(np.isfinite(scale) & (scale>.03)):
        raise ValueError('Support evidence lies behind the attributed camera')
    return origin+rays*scale[:,None]


def fit_round_support(mapping, original, recipe):
    """Refit a round boundary on an independently attributed support plane."""
    from scipy.optimize import least_squares

    normal = np.asarray(original['normal_camera'], float)
    vertices = np.asarray(original['vertices_camera_m'], float)
    origin = vertices.mean(axis=0)
    axes = np.linalg.svd(normal[None], full_matrices=True)[2][1:]
    fit_views, check_views = recipe['fit_views'], recipe['holdout_views']
    indices = [row['frame_index'] for row in fit_views + check_views]
    if len(fit_views) < 2 or len(check_views) < 2 or len(set(indices)) != len(indices):
        raise ValueError('Reserve two different complete RGB views for round support validation')

    def samples(row):
        frame = row['frame_index']
        points = np.asarray(row['observed_points'], float)
        if (not 0 <= frame < len(mapping.times) or points.ndim != 2 or points.shape[1] != 2
                or len(points) < 5 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points >= mapping.size)
                or len(np.unique(points, axis=0)) != len(points)):
            raise ValueError('Mark five distinct visible rim pixels on the rectified RGB grid')
        mapping.image(frame)
        return (plane_points(mapping, frame, points, normal, normal @ origin) - origin) @ axes.T

    points = np.concatenate([samples(row) for row in fit_views])
    radius = float(np.median(np.linalg.norm(vertices - origin, axis=1)))

    def residual(parameters, xy):
        return np.linalg.norm(xy - parameters[:2], axis=1) - parameters[2]

    contour_authority = recipe.get('fit_policy') == 'visible_contour'
    bounds = ([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, np.inf]) if contour_authority else (-np.inf,np.inf)
    fit = least_squares(residual, [0., 0., radius], args=(points,), loss='soft_l1', f_scale=.005,
                        bounds=bounds)
    angles = np.sort(np.arctan2(*(points - fit.x[:2]).T[::-1]))
    angle_gap = float(np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])))
    if not contour_authority and not .65 * radius <= fit.x[2] <= 1.35 * radius:
        raise ValueError('Visible arcs do not constrain a circle on the existing plane')
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Circle fit failed. Check the same physical edge across the distinct source frames')
    if angle_gap >= np.pi:
        degrees = float(np.degrees(angle_gap))
        raise ValueError(f'Visible rim leaves an unsupported arc of {degrees:.1f} degrees. '
                         'Mark the opposite side of the same rim in more informative rectified views')
    circle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    xy = fit.x[:2] + fit.x[2] * np.stack((np.cos(circle), np.sin(circle)), axis=1)
    support = dict(original, vertices_camera_m=(origin + xy @ axes).tolist())
    support.pop('solid_vertices_camera_m', None)
    # The original surface sets the simulation height. These measurements constrain its perimeter.
    support['round_profile'] = {'center': (origin + fit.x[:2] @ axes).tolist(),
                                'radius_m': float(fit.x[2]), 'visual_style': recipe['visual_style']}
    if rim := recipe.get('physical_rim'):
        width, height = float(rim['width_m']), float(rim['height_m'])
        if not (0 < width < fit.x[2] and 0 < height <= width and rim.get('authority','').strip()):
            raise ValueError('A physical rim needs viable dimensions and an explicit source or approximation basis')
        support['round_profile']['physical_rim'] = dict(width_m=width,height_m=height,authority=rim['authority'])
    if recipe['visual_style'] not in ('plain', 'light_concentric'):
        raise ValueError('Unknown round support appearance')
    holdout = []
    for row in check_views:
        xy = samples(row)
        old_m = _boundary_distance(xy, (vertices - origin) @ axes.T)
        new_m = np.abs(residual(fit.x, xy))
        holdout.append(dict(frame_index=row['frame_index'], points=len(xy),
                            previous_p75_m=float(np.quantile(old_m, .75)),
                            p75_m=float(np.quantile(new_m, .75))))
    fit_p75 = float(np.quantile(np.abs(residual(fit.x, points)), .75))
    checks = dict(fit_p75_m=fit_p75, holdout=holdout, radius_m=float(fit.x[2]),
                  visual_consistent=bool(fit_p75 <= .012 and all(r['p75_m'] <= .012 for r in holdout)))
    if contour_authority:
        checks.update(parent_footprint_radius_estimate_m=radius,
                      largest_unsampled_arc_deg=float(np.degrees(angle_gap)))
    return support, checks


def effective_support_selection(components, fitted_component, scope, checks):
    if not scope:
        return components
    kept = scope['retained_components']
    current_ids = [row['component_id'] for row in components]
    if (not scope['reason'].strip() or len(kept) != len(set(kept)) or
            not set(kept) <= set(current_ids) or fitted_component not in kept):
        raise ValueError('Name distinct effective support components and their source-grounded task role')
    checks['effective_working_scope'] = dict(
        retained_components=kept, omitted_components=[key for key in current_ids if key not in kept],
        reason=scope['reason'])
    return [row for row in components if row['component_id'] in kept]


def _boundary_distance(points, boundary):
    from .visual_support import _distance_to_edges

    return _distance_to_edges(points, boundary)


def rebuild_round_support(parent_path, recipe_path, output):
    """Publish a standalone round support revision without rewriting its parent."""
    import json
    from pathlib import Path
    from agent_retarget.common import digest, dump
    from .scene_geometry import validate_scene
    from .visual_support import CHECK, RGBMap, SCHEMA

    parent_path, recipe_path, output = (Path(p).resolve() for p in (parent_path, recipe_path, output))
    scene = validate_scene(parent_path)
    if scene['schema'] != SCHEMA:
        raise ValueError('Round support rebinding requires a calibrated RGB support parent')
    mapping = RGBMap(scene['camera_source_manifest'], scene['camera_trajectory']['receipt'])
    if mapping.camera_binding() != scene['camera_trajectory']:
        raise ValueError('RGB round support and camera track disagree')
    recipe = json.loads(recipe_path.read_text())
    index = next(i for i, row in enumerate(scene['supports']) if row['component_id'] == recipe['component_id'])
    support, checks = fit_round_support(mapping, scene['supports'][index], recipe)
    scene['supports'][index] = support
    scene['supports'] = effective_support_selection(
        scene['supports'], support['component_id'], recipe.get('effective_working_scope'), checks)
    scene['state'] = 'proposed' if checks['visual_consistent'] else 'inconsistent'
    leaf = {'parent': dict(path=str(parent_path), sha256=digest(parent_path)),
            'recipe': dict(path=str(recipe_path), sha256=digest(recipe_path))}
    scene['input_sha256'].update({row['path']: row['sha256'] for row in leaf.values()})
    output.mkdir(parents=True)
    path = output/'SCENE.json'
    dump(path, scene)
    dump(output/CHECK, dict(scene_sha256=digest(path), source_frames=len(mapping.times),
                           round_support_evidence=leaf, round_support_checks=checks,
                           visual_consistent=checks['visual_consistent']))
    validate_scene(path, require_consistent=False)
    return path


def platter_checks(mapping, support, observations):
    normal=np.asarray(support['normal_camera'],float)
    vertices=np.asarray(support['vertices_camera_m'],float)
    centre=vertices.mean(axis=0)
    radius=float(np.median(np.linalg.norm(vertices-centre,axis=1)))
    rows=[]
    for observation in observations:
        frame=observation['frame_index']
        samples=plane_points(mapping,frame,observation['observed_points'],normal,normal@centre)
        distances=np.abs(np.linalg.norm(samples-centre,axis=1)-radius)
        rows.append(dict(frame_index=frame,points=len(samples),p75_m=float(np.quantile(distances,.75))))
    return rows


def tabletop_checks(mapping, support, tracks):
    normal=np.asarray(support['normal_camera'],float)
    offset=float(normal@np.mean(support['vertices_camera_m'],axis=0))
    results=[]
    for track in tracks:
        anchor,*remaining=track
        world=plane_points(mapping,anchor['frame_index'],[anchor['pixel']],normal,offset)[0]
        errors=[]
        for observation in remaining:
            competing=plane_points(mapping,observation['frame_index'],[observation['pixel']],normal,offset)[0]
            errors.append(float(np.linalg.norm(world-competing)))
        results.append(dict(views=len(track),p75_m=float(np.quantile(errors,.75))))
    return results


def check(mapping, supports, evidence):
    """Keep a 12 mm holdout bound and require several independent source views."""
    table,platter=supports
    worktop=tabletop_checks(mapping,table,evidence['tabletop_holdout_tracks'])
    rim=platter_checks(mapping,platter,evidence['platter_holdout_views'])
    if not worktop or not rim:
        raise ValueError('Both supports need independent RGB evidence')
    table_error=float(np.quantile([row['p75_m'] for row in worktop],.75))
    rim_error=float(np.quantile([row['p75_m'] for row in rim],.75))
    up=np.asarray(table['normal_camera'],float)
    height=float((np.mean(platter['vertices_camera_m'],axis=0)-np.mean(table['vertices_camera_m'],axis=0))@up)
    return dict(tabletop=worktop,platter=rim,tabletop_p75_m=table_error,platter_p75_m=rim_error,
                platter_height_m=height,visual_consistent=bool(
                    len(worktop)>=5 and len(rim)>=4 and table_error<=.012 and rim_error<=.012
                    and 0<=height<=.04))
