"""Render the compiled state onto the pinhole pixel grid of one source frame."""
import numpy as np
from PIL import Image


def render_source_grid(renderer, data, base_camera, world_from_camera, intrinsics, source_size, pane_size):
    """OpenCV camera axes, pixel centres at integers. Output has the same field of view as RGB."""
    width, height = source_size
    w, h = pane_size
    k = np.asarray(intrinsics, dtype=float)
    pose = np.asarray(world_from_camera, dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0
            or not np.allclose(k[2], [0,0,1]) or k[1,0] != 0):
        raise ValueError("The source comparison requires a validated pinhole or rectified RGB grid.")
    if (pose.shape != (4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0,0,0,1])
            or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3,:3]), 1, atol=1e-5)):
        raise ValueError("Expected a rigid source camera-to-native-world transform.")
    # Render enough centred rays, then sample the original optical centre, fx/fy and skew.
    rays_from_edge = np.linalg.inv(k) @ np.array([[1,0,-.5],[0,1,-.5],[0,0,1]])
    corners = rays_from_edge @ [[0,width,width,0],[0,0,height,height],[1,1,1,1]]
    rw, rh = renderer.width, renderer.height
    f = min(rw/(2*max(abs(corners[0]))), rh/(2*max(abs(corners[1]))))
    renderer.update_scene(data, camera=base_camera)
    for eye in renderer.scene.camera:
        eye.pos[:] = pose[:3,3]
        eye.forward[:] = pose[:3,2]
        eye.up[:] = -pose[:3,1]
        eye.frustum_top = eye.frustum_near * rh/(2*f)
        eye.frustum_bottom = -eye.frustum_top
        eye.frustum_center = 0.
        eye.frustum_width = 0.
        eye.orthographic = 0
    pixels = Image.fromarray(renderer.render().copy())
    edge_map = np.array([[f,0,rw/2],[0,f,rh/2],[0,0,1]]) @ rays_from_edge @ np.diag([width/w,height/h,1])
    return pixels.transform((w,h), Image.Transform.AFFINE, tuple(edge_map[:2].ravel()),
                            resample=Image.Resampling.BILINEAR)
