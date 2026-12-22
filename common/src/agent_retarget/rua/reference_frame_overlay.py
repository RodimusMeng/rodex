"""Project the CURRENT reference frame into unchanged original RGB pixels.

Adapted mechanism: DexAgent's given/setup/estimate camera registration shares
one rig camera and draws a metric grid. Here measured multiview cameras remain
fixed; a grid is diagnostic and does not certify a measured tabletop/contact.
"""
import numpy as np


def draw(image,camera_from_world,intrinsics,*,half_extent_m=.4,spacing_m=.1):
    from PIL import ImageDraw
    E=np.asarray(camera_from_world,float);K=np.asarray(intrinsics,float)
    if E.shape!=(4,4) or K.shape!=(3,3):raise ValueError('Explicit current frame/camera transform and K required')
    ink=ImageDraw.Draw(image);w,h=image.size
    def line(a,b,color,width=1):
        points=np.array([a,b],float);camera=points@E[:3,:3].T+E[:3,3]
        if np.any(camera[:,2]<=1e-6):return
        pixels=camera@K.T;pixels=pixels[:,:2]/pixels[:,2:3]
        if np.isfinite(pixels).all() and np.max(np.abs(pixels))<1e7:
            ink.line([tuple(pixels[0]),tuple(pixels[1])],fill=color,width=width)
    for u in np.arange(-half_extent_m,half_extent_m+spacing_m*.1,spacing_m):
        line([u,-half_extent_m,0],[u,half_extent_m,0],(180,180,60))
        line([-half_extent_m,u,0],[half_extent_m,u,0],(180,180,60))
    for axis,color in enumerate([(255,60,60),(60,255,60),(60,150,255)]):
        end=np.zeros(3);end[axis]=.1;line([0,0,0],end,color,3)
    ink.text((5,max(2,h-28)),'CURRENT FRAME | 10cm grid | not certified tabletop',fill='yellow')
    return dict(grid_spacing_m=spacing_m,grid_plane_world_z=0.,plane_authority='Current reference workspace coordinate plane; observation/agent review required',
        camera_from_world=E.tolist(),intrinsics=K.tolist(),measured_camera_changed=False,contact_or_support_certified=False)
