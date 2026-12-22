"""Current-input hand editing for generated RUA1 programs and library procedures.

Only attributed estimated hands are editable. Source time, objects, assets and
calibration are absent from the mutation API. A commit creates a new revision;
its observations and kinematic checks must be repeated before publication.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .program import Tool, ToolFeedbackError
from .observe import obj

PALM=[0,5,9,13,17]
EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
       (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
       (0,17),(17,18),(18,19),(19,20)]


def align_roots(before,after,roots):
    a=before[:,PALM]-before[:,0,None];b=after[:,PALM]-after[:,0,None]
    u,_,vt=np.linalg.svd(np.einsum('tji,tjk->tik',a,b))
    rotation=vt.transpose(0,2,1)@u.transpose(0,2,1)
    negative=np.linalg.det(rotation)<0
    vt[negative,-1]*=-1
    rotation=vt.transpose(0,2,1)@u.transpose(0,2,1)
    return rotation@roots


def committed_hand_changes(parent, motion, geometry):
    """Measure the resulting arrays against the actual parent, after any constraints."""
    def frame_windows(mask):
        indices = np.flatnonzero(mask)
        return [[int(group[0]),int(group[-1])] for group in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
                if len(group)]

    changes = {}
    for side in parent.active_hands:
        positions = side + '_wrist_positions'
        rotations = side + '_wrist_rotations'
        joints = side + '_joints'
        wrist = np.linalg.norm(motion[positions] - parent.motion[positions], axis=-1)
        landmarks = np.linalg.norm(geometry[joints] - parent.geometry[joints], axis=-1).max(axis=-1)
        relative = motion[rotations] @ parent.motion[rotations].transpose(0, 2, 1)
        angles = Rotation.from_matrix(relative).magnitude()
        wrist_changed = (wrist > 1e-9) | (angles > 1e-9)
        old_local = (parent.geometry[joints]-parent.motion[positions][:,None,:]) @ parent.motion[rotations]
        local = (geometry[joints]-motion[positions][:,None,:]) @ motion[rotations]
        fingers_changed = np.linalg.norm(local-old_local,axis=-1).max(axis=-1)>1e-9
        all_changed = wrist_changed | (landmarks > 1e-9)
        frames = np.flatnonzero(all_changed)
        changes[side] = dict(max_wrist_translation_m=float(wrist.max()),
            max_landmark_displacement_m=float(landmarks.max()),
            max_wrist_rotation_rad=float(angles.max()), changed_frame_count=int(len(frames)),
            frame_range=[int(frames[0]), int(frames[-1])] if len(frames) else None,
            changed_frame_windows=frame_windows(all_changed), wrist_frame_windows=frame_windows(wrist_changed),
            finger_frame_windows=frame_windows(fingers_changed))
    return changes


class HandEdits:
    def __init__(self,current,commit):
        self.current=current;self.commit_revision=commit;self.pending=None

    def working(self):
        version=self.current['revision']
        if self.pending is None or self.pending['revision']!=version:
            source=self.current['adapter']
            self.pending=dict(revision=version,motion={k:v.copy() for k,v in source.motion.items()},
                geometry={k:v.copy() for k,v in source.geometry.items()},edits=[])
        return self.pending

    def read(self,start,stop):
        source=self.current['adapter'];n=len(source.sample()['source_time_s'])
        if type(start)is not int or type(stop)is not int or not 0<=start<stop<=n or stop-start>128:
            raise ToolFeedbackError('Read at most 128 consecutive original motion frames')
        state=self.working();sample=source.sample()
        return dict(revision=state['revision'],start=start,stop=stop,
            source_time_s=sample['source_time_s'][start:stop].tolist(),
            joints_source_m={s:state['geometry'][s+'_joints'][start:stop].tolist() for s in source.active_hands},
            object_ids=list(map(str,sample['object_ids'])),
            object_transforms_source=source.motion['object_transforms'][start:stop].tolist(),
            coordinates='Original calibrated source frame, metres; not canonical render coordinates',
            pending_edits=len(state['edits']))

    def write(self,hand,start,joints_source_m,reason):
        source=self.current['adapter'];state=self.working()
        value=np.asarray(joints_source_m,float)
        if (hand not in source.active_hands or type(start)is not int or value.ndim!=3
                or value.shape[1:]!=(21,3) or not 1<=len(value)<=128 or start<0
                or start+len(value)>len(source.geometry[hand+'_joints'])
                or not np.isfinite(value).all() or not reason.strip()):
            raise ToolFeedbackError('Write 1–128 finite complete 21-joint estimated hand frames with an observation-backed reason')
        before=source.geometry[hand+'_joints'][start:start+len(value)]
        a=np.array([np.linalg.norm(before[:,j]-before[:,i],axis=1) for i,j in EDGES])
        b=np.array([np.linalg.norm(value[:,j]-value[:,i],axis=1) for i,j in EDGES])
        # Editing may rearticulate, not collapse fingers to points or enlarge a
        # hand to cover distant objects. This is an anatomical import safeguard,
        # not a new task or physics acceptance threshold.
        invalid = (a < 1e-6) | (b < .5*a) | (b > 1.5*a)
        if invalid.any():
            edge, frame = np.argwhere(invalid)[0]
            first, second = EDGES[edge]
            correction = ('Check the upstream degenerate landmarks before editing.'
                          if a[edge, frame] < 1e-6 else
                          'Rearticulate around the parent joint and preserve the measured segment length.')
            raise ToolFeedbackError(
                f'Preserve the measured {hand} hand anatomy at source frame {start+frame}. '
                f'Landmarks {first}–{second} measure {a[edge,frame]*1000:.2f} mm in the parent and '
                f'{b[edge,frame]*1000:.2f} mm in the edit, outside the valid baseline or 50% change range. '
                + correction)
        stop=start+len(value)
        state['geometry'][hand+'_joints'][start:stop]=value
        state['motion'][hand+'_wrist_positions'][start:stop]=value[:,0]
        state['motion'][hand+'_wrist_rotations'][start:stop]=align_roots(before,value,
            source.motion[hand+'_wrist_rotations'][start:stop])
        state['edits'].append(dict(hand=hand,start=start,stop=stop,reason=reason))
        return dict(pending=True,hand=hand,start=start,stop=stop,committed=False,
                    current_reference_unchanged=True)

    def commit(self,reason):
        state=self.working()
        if not state['edits'] or not reason.strip():raise ToolFeedbackError('Commit actual pending hand edits with their measured hypothesis')
        result=self.commit_revision(state,reason)
        self.pending=None
        return result

    def tools(self):
        joints=dict(type='array',minItems=1,maxItems=128,items=dict(type='array',minItems=21,maxItems=21,
            items=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))))
        return [Tool('read_hand_window','Read a bounded current-input window for generated repair code. Pending edits are visible; original objects and clock are read-only.',
            self.read,obj(dict(start=dict(type='integer'),stop=dict(type='integer'))),dict(type='object')),
            Tool('write_hand_window','Stage observation-grounded estimated joints in source metres. Edit wrist and articulation with code derived from current input; no object or calibration editing. Does not change the active reference until commit.',
            self.write,obj(dict(hand=dict(enum=self.current['adapter'].active_hands),start=dict(type='integer'),joints_source_m=joints,reason=dict(type='string',minLength=1))),dict(type='object')),
            Tool('commit_hand_revision','Create a new full-clock reference from pending hand edits. The actual_parent_changes receipt measures committed wrist, landmark and orientation changes. Repeat current-version visual and kinematic checks.',
            self.commit,obj(dict(reason=dict(type='string',minLength=1))),dict(type='object'))]
