"""Source-frame assembly checks inside the native Reconstruction author loop."""
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.scene_init.source_frame_registration import declared_source_frame_transforms

SOURCE_FRAME_AUTHOR_GUIDANCE = (
    "The GT member coordinate system and the physical joint frame are independent. "
    "Keep the joint origin at the evidenced pivot, and keep visuals and collisions in their actual link-local frame. "
    "For every tracked link, including the root, declare the transform used to place its original raw mesh in "
    "that link: set part.meta['registered_source_origin_in_link_m'] to the coordinates of the raw origin "
    "in the link, and part.meta['raw_axes_in_link_rpy'] to the raw axes in the link, in xyz radians. "
    "Include the USDCraft import normalization (such as an up-axis change) if you used the normalized mesh. "
    "Use the transform that actually placed the geometry. The compiled URDF and the same-revision source-frame "
    "check in validate_model verify the declaration against pair/assembly_frames.json. "
    "Keep joints passive and within the measured travel."
)


def frame_order(motion, operation, root, members, registration):
    keyframes = {0}
    for phase in operation.card['phases']:
        if set(members).intersection(phase['entity_ids']):
            keyframes.update((phase['start'],phase['end']))
    return frame_order_at_times(motion, root, members, registration,
                                [operation.clock[frame] for frame in sorted(keyframes)])


def frame_order_at_times(motion, root, members, registration, source_times):
    ids = list(map(str,motion['object_ids']))
    poses = motion['object_transforms']
    times = motion['source_time_s']
    samples = set()
    for stamp in source_times:
        i = min(int(np.searchsorted(times,stamp)),len(times)-1)
        samples.add(min((max(0,i-1),i),key=lambda j: abs(times[j]-stamp)))
    relative = {}
    for member in members:
        if member==root:
            continue
        track = np.linalg.solve(poses[:,ids.index(root)],poses[:,ids.index(member)])
        relative[member] = track
        # Select and label a measured maximum excursion, without treating one outlier as a veto.
        rot = Rotation.from_matrix(track[:,:3,:3] @ track[0,:3,:3].T).magnitude()
        samples.add(int(rot.argmax()))
    return dict(root=root, members=list(members), position_tolerance_m=registration.get('registration_position_tolerance_m',.01),
                rotation_tolerance_rad=registration.get('registration_rotation_tolerance_rad',.1),
                require_source_frame_declarations=True,
                samples=[dict(motion_index=i,time_s=float(times[i]),T_root_member={k:v[i].tolist()
                              for k,v in relative.items()}) for i in sorted(samples|{0})])


def _origin(joint):
    elem=joint.find('origin')
    T=np.eye(4)
    if elem is not None:
        T[:3,3]=[float(x) for x in elem.get('xyz','0 0 0').split()]
        T[:3,:3]=Rotation.from_euler('xyz',[float(x) for x in elem.get('rpy','0 0 0').split()]).as_matrix()
    return T


def _checked_compile_declarations(urdf, compiler_receipt):
    path=Path(compiler_receipt) if compiler_receipt is not None else Path(urdf).with_name('compile_report.json')
    if not path.is_file() and compiler_receipt is None:
        return None
    report=json.loads(path.read_bytes())
    declaration=report.get('source_frame_metadata')
    if declaration is None:
        return None
    urdf_sha256=hashlib.sha256(Path(urdf).read_bytes()).hexdigest()
    if (declaration.get('compiled_urdf_sha256')!=urdf_sha256
            or report.get('artifacts',{}).get('model.urdf')!=urdf_sha256):
        raise ValueError('Author source-frame declarations describe a different compiled URDF')
    return declaration


def inspect(urdf, order, *, frame_metadata=None, compiler_receipt=None):
    """Check measured source frames while preserving the installed axis and pivot."""
    if frame_metadata is None:
        frame_metadata=_checked_compile_declarations(urdf,compiler_receipt)
    tree=ET.parse(urdf).getroot()
    parents={j.find('child').get('link'):j for j in tree.findall('joint')}
    root=order['root']
    links={link.get('name') for link in tree.findall('link')}
    missing=sorted(set(order['members'])-links)
    frame_metadata=frame_metadata or {}
    frames=declared_source_frame_transforms(
        {name:name for name in order['members'] if name in links},
        frame_metadata.get('model_meta',{}),frame_metadata.get('link_meta',{}))
    released_root_from_link=np.linalg.inv(frames.get(root,np.eye(4)))
    findings=[]
    undeclared = sorted(links.intersection(order['members']) - frames.keys())
    if order.get('require_source_frame_declarations') and undeclared:
        findings.append(dict(
            reason='The compiled asset did not declare every tracked source-to-link transform',
            undeclared_members=undeclared,
        ))
    diagnostics=[]
    initial_joint_positions={}
    for member in order['members']:
        if member==root or member in missing:
            continue
        current=member
        chain=[]
        seen=set()
        while current!=root and current in parents and current not in seen:
            seen.add(current)
            joint=parents[current]
            chain.append(joint)
            current=joint.find('parent').get('link')
        root_offset=np.eye(4)
        if current!=root:
            # The importer can remove a fixed wrapper above the named root and its siblings.
            ancestors={member}
            ancestors.update(j.find('parent').get('link') for j in chain)
            cursor=root
            visited=set()
            while cursor not in ancestors and cursor in parents and cursor not in visited:
                visited.add(cursor)
                joint=parents[cursor]
                if joint.get('type')!='fixed':
                    break
                root_offset=_origin(joint)@root_offset
                cursor=joint.find('parent').get('link')
            if cursor not in ancestors:
                diagnostics.append(dict(member=member,scope='native registration required across moving root branch'))
                continue
            while chain and chain[-1].find('parent').get('link')!=cursor:
                chain.pop()
            root_offset=np.linalg.inv(root_offset)
        movable=[j for j in chain if j.get('type')!='fixed']
        if len(movable)>1 or (movable and movable[0].get('type') not in ('continuous','revolute')):
            diagnostics.append(dict(member=member,scope='native registration required for this joint topology'))
            continue
        T=root_offset
        axis=None
        pivot=None
        for joint in reversed(chain):
            T=T@_origin(joint)
            if movable and joint is movable[0]:
                a=joint.find('axis')
                u=np.array([float(x) for x in ('1 0 0' if a is None else a.get('xyz','1 0 0')).split()])
                if u.shape!=(3,) or not np.isfinite(u).all() or np.linalg.norm(u)==0:
                    raise ValueError('Compiled hinge needs a finite nonzero axis')
                axis=T[:3,:3]@(u/np.linalg.norm(u))
                pivot=T[:3,3].copy()
        T=released_root_from_link@T@frames.get(member,np.eye(4))
        if axis is not None:
            axis=released_root_from_link[:3,:3]@axis
            pivot=released_root_from_link[:3,:3]@pivot+released_root_from_link[:3,3]
        first=np.asarray(order['samples'][0]['T_root_member'][member])
        start = T
        if axis is not None and (np.linalg.norm(first[:3, 3] - T[:3, 3]) > order['position_tolerance_m']
                                or Rotation.from_matrix(first[:3, :3] @ T[:3, :3].T).magnitude() > order['rotation_tolerance_rad']):
            joint = movable[0]
            name = joint.get('name')
            q = Rotation.from_matrix(first[:3, :3] @ T[:3, :3].T).as_quat()
            angle = 2 * np.arctan2(float(q[:3] @ axis), float(q[3]))
            limit = joint.find('limit')
            if joint.get('type') == 'revolute' and limit is not None and {'lower', 'upper'} <= limit.attrib.keys():
                lo, hi = map(float, (limit.get('lower'), limit.get('upper')))
                angle += 2 * np.pi * round(((lo + hi) / 2 - angle) / (2 * np.pi))
                angle = float(np.clip(angle, lo, hi))
            else:
                angle = float((angle + np.pi) % (2 * np.pi) - np.pi)
            if name in initial_joint_positions:
                angle = initial_joint_positions[name]
            turn = Rotation.from_rotvec(angle * axis).as_matrix()
            start = T.copy()
            start[:3, :3] = turn @ T[:3, :3]
            start[:3, 3] = pivot + turn @ (T[:3, 3] - pivot)
            if (name and np.linalg.norm(first[:3, 3] - start[:3, 3]) <= order['position_tolerance_m']
                    and Rotation.from_matrix(first[:3, :3] @ start[:3, :3].T).magnitude() <= order['rotation_tolerance_rad']):
                initial_joint_positions[name] = angle
        p=float(np.linalg.norm(first[:3,3]-start[:3,3]))
        rot=float(Rotation.from_matrix(first[:3,:3]@start[:3,:3].T).magnitude())
        if p>order['position_tolerance_m'] or rot>order['rotation_tolerance_rad']:
            findings.append(dict(member=member,reason='Initial source frame cannot be reached with the installed joint',
                                 motion_index=0,translation_m=p,rotation_rad=rot,
                                 expected_T_root_member=first.tolist(),actual_T_root_member=start.tolist()))
        contradictions=[]
        worst=None
        for sample in order['samples'][1:]:
            ref=np.asarray(sample['T_root_member'][member])
            delta=Rotation.from_matrix(ref[:3,:3]@first[:3,:3].T)
            v=delta.as_rotvec()
            angle=float(np.linalg.norm(v))
            if axis is None:
                residual=angle
            else:
                # Minimum SO(3) distance to any rotation about the installed axis.
                # Even unlimited travel cannot explain this perpendicular component.
                q=delta.as_quat()
                residual=2*np.arcsin(np.clip(np.linalg.norm(np.cross(q[:3],axis)),0,1))
            row=dict(motion_index=sample['motion_index'],time_s=sample['time_s'],rotation_error_lower_bound_rad=float(residual),
                     source_rotation_rad=angle,observed_axis_parent=(v/angle).tolist() if angle>1e-8 else None)
            if worst is None or residual>worst['rotation_error_lower_bound_rad']:
                worst=row
            # Both endpoints can already have a registration error of up to tolerance.
            if residual>2*order['rotation_tolerance_rad']:
                contradictions.append(row)
        diagnostics.append(dict(member=member,installed_axis_parent=axis.tolist() if axis is not None else None,
                                joint=movable[0].get('name') if movable else None,worst_sample=worst))
        if pivot is not None:
            at_child = first[:3,:3].T @ (pivot-first[:3,3])
            allowance = 2*(order['position_tolerance_m']+
                           2*np.sin(order['rotation_tolerance_rad']/2)*np.linalg.norm(at_child))
            limit=movable[0].find('limit')
            limited=(movable[0].get('type')=='revolute' and limit is not None and
                     'lower' in limit.attrib and 'upper' in limit.attrib)
            failing=[]
            for sample in order['samples'][1:]:
                ref=np.asarray(sample['T_root_member'][member])
                drift=float(np.linalg.norm(ref[:3,:3]@at_child+ref[:3,3]-pivot))
                gap=0.
                if limited:
                    lo,hi=map(float,(limit.get('lower'),limit.get('upper')))
                    q=Rotation.from_matrix(ref[:3,:3]@T[:3,:3].T).as_quat()
                    along=float(q[:3]@axis)
                    best=2*np.arctan2(along,q[3])
                    # Pick the equivalent revolution closest to the declared interval.
                    best+=2*np.pi*round(((lo+hi)/2-best)/(2*np.pi))
                    angle=np.clip(best,lo,hi)
                    feasible=np.clip(abs(q[3]*np.cos(angle/2)+along*np.sin(angle/2)),0,1)
                    gap=float(2*np.arccos(feasible))
                if drift>allowance or gap>order['rotation_tolerance_rad']:
                    failing.append(dict(motion_index=sample['motion_index'],time_s=sample['time_s'],
                                        pivot_drift_m=drift,allowed_pivot_drift_m=float(allowance),
                                        minimum_orientation_error_with_limits_rad=gap))
            if len(failing)>=2:
                findings.append(dict(member=member,reason='Source frames incompatible with the installed pivot or allowed travel',
                                     pivot_parent_m=pivot.tolist(),examples=sorted(failing,key=lambda row:max(
                                         row['pivot_drift_m']/allowance,row['minimum_orientation_error_with_limits_rad']/order['rotation_tolerance_rad']),reverse=True)[:2]))
        if len(contradictions)>=2:
            findings.append(dict(member=member,reason='Multiple source samples exceed the permitted relative orientation residual',
                                 installed_axis_parent=axis.tolist() if axis is not None else None,worst=worst,
                                 other_sample=next(row for row in contradictions if row!=worst)))
    return dict(ok=not (missing or findings),missing_source_links=missing,findings=findings,
                diagnostics=diagnostics,declared_source_frames_checked=sorted(frames),
                initial_joint_positions=initial_joint_positions,
                **({'source_frame_declarations_missing': undeclared, 'author_action': SOURCE_FRAME_AUTHOR_GUIDANCE}
                   if undeclared and (order.get('require_source_frame_declarations') or findings) else {}))
