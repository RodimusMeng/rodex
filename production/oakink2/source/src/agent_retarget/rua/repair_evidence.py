"""Measured, paged public evidence for offline repair; no private scorer IO."""
from pathlib import Path
import json
import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .offline_contracts import complete


class Evidence:
    def __init__(self, candidate, output, active_hands):
        import mujoco
        from agent_retarget.retarget.estimated_evaluation import evaluate
        self.candidate, self.output = Path(candidate).resolve(), Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.active_hands = active_hands
        execution = self.candidate/'execution'
        self.report = json.loads((execution/'EXECUTION.json').read_text())
        if not complete(self.report):
            raise ValueError('Repair evidence requires a complete independently replayed execution')
        # This scorer uses only the immutable generation reference. Never read
        # metrics/dexagent, evaluation-only truth or downstream private feedback.
        self.metrics = evaluate(self.candidate, self.output/'public_agreement')
        self.agreement = self.metrics.get('provided_reference_agreement',
                                          self.metrics.get('estimated_reference_agreement'))
        self.model = mujoco.MjModel.from_binary_path(str(execution/'model.mjb'))
        self.protocol = json.loads((execution/'protocol.json').read_text())
        self.bindings = self.protocol['object_bindings']
        self.inspection_bindings=self.bindings
        self.scene_context=None
        parent=self.candidate/'prepared'
        if (parent/'RECONSTRUCTED_BACKGROUND.json').is_file():
            from agent_retarget.retarget.source_bundle import inspection_scene_context
            self.inspection_bindings,self.scene_context=inspection_scene_context(parent)
            if self.scene_context['tracked_reference_objects'] != [b['object_id'] for b in self.bindings]:
                raise ValueError('Public scene context changed the evaluated object scope')
            if digest(parent/'model.mjb') != digest(execution/'model.mjb'):
                raise ValueError('Scene context does not bind the actual execution model')
        with np.load(execution/'execution.npz', allow_pickle=False) as z:
            self.arrays = {k:z[k].copy() for k in z.files}
        with np.load(self.output/'public_agreement/agreement.npz', allow_pickle=False) as z:
            self.errors = {k:z[k].copy() for k in z.files}
        from ..contact_observation import normalized_contact_records
        from ..retarget.contact_evidence import contact_channel
        self.contact_archive = contact_channel(execution, self.report)
        self.contacts = normalized_contact_records(self.model, self.inspection_bindings,
                                                  self.contact_archive, lazy=True)
        if self.contact_archive is not None:
            self.contact_archive.validate_clock(self.arrays['reference_source_time_s'])
            if len(self.contacts) != len(self.arrays['ctrl']):
                raise ValueError('Contact evidence is not on the committed control clock')
        files = [execution/n for n in ('EXECUTION.json','execution.npz','model.mjb','protocol.json')]
        files += [self.candidate/'prepared/reference.npz']
        if self.scene_context is not None:
            files += [parent/n for n in ('BINDINGS.json','BACKGROUND_BINDINGS.json',
                'RECONSTRUCTED_BACKGROUND.json','ASSETS.json') if (parent/n).is_file()]
        self.hashes = {str(p):digest(p) for p in files}
        self.contact_bindings = self.contact_archive.bindings if self.contact_archive is not None else {}
        self.hashes.update(self.contact_bindings)
        self.read_indices = set()
        self.images = {}
        self.image_indices = set()
        self.query_count = 0
        self.sample_cache = {}
        self.media = self.candidate/'source_review/media'
        if not (self.media/'VIDEO_SOURCE.json').exists(): self.media = self.candidate/'videos'
        self.summary = self._summary()
        if self.scene_context is not None:self.summary['scene_context']=self.scene_context
        write(self.output/'EVIDENCE.json', dict(self.summary,input_sha256=self.hashes))

    def check(self):
        if self.contact_archive is not None:
            self.contact_archive.verify()
        if any(digest(p) != h for p,h in self.hashes.items() if p not in self.contact_bindings):
            raise ValueError('Public repair evidence changed')

    def bind_media(self, media):
        self.media = Path(media).resolve()
        seal = self.media/'VIDEO_SOURCE.json'
        movie = self.media/'result.mp4'
        value = json.loads(seal.read_text())
        if (value['video_sha256'] != digest(movie) or
                value['execution_sha256'] != digest(self.candidate/'execution/execution.npz')):
            raise ValueError('Comparison must show this actual complete execution')
        self.hashes[str(seal)] = digest(seal)
        self.hashes[str(movie)] = digest(movie)
        self.summary['channels']['source_video'] = 'available'

    def _summary(self):
        a = self.arrays
        indices = np.unique(np.linspace(0, len(a['ctrl'])-1, min(40,len(a['ctrl'])), dtype=int))
        self.overview_indices = indices.tolist()
        curves = [dict(control_frame=int(i), source_s=float(a['reference_source_time_s'][i]),
            position_error_m=self.errors['position_error_m'][i].tolist(),
            rotation_error_rad=self.errors['rotation_error_rad'][i].tolist(),
            contact_count=(len(self.contacts[i]) if self.contacts is not None
                           and isinstance(self.contacts[i],list) else None)) for i in indices]
        return dict(kind='public_generation_reference_evidence',private_gt_used=False,
            reference_kind=self.metrics['reference_kind'], physical_valid=self.metrics['physical_valid'],
            controls=len(a['ctrl']), source_knots=a['source_clock_knots_s'].tolist(),
            execution_knots=a['execution_clock_knots_s'].tolist(),
            object_ids=[b['object_id'] for b in self.bindings], agreement=self.agreement,
            curves=curves, solver_windows=[{k:w.get(k) for k in
                ('start_control_step','reward','speculative_microsteps','window_wall_s',
                 'valid_candidate_count','invalid_candidate_count')} for w in self.report.get('windows',[])],
            channels=dict(commands='available',qpos='available',qvel='available',
                actuator_output='unavailable: not archived by this execution provider',
                contacts='available: control endpoints only' if self.contacts is not None else
                    'unavailable: provider did not archive contacts',
                contact_force='Inspect per-contact fields; absent is unavailable, never zero',
                source_video='available' if (self.media/'result.mp4').exists() else 'unavailable'),
            measurement_limit='Geometry is kinematic; no contact record implies no force claim')

    def inspect(self, indices):
        from agent_retarget.retarget.reference_geometry import snapshot
        self.check()
        if not 1 <= len(indices) <= 8:
            raise ValueError('Request 1–8 control indices; cached reads are free')
        if any(type(i) is not int or not 0 <= i < len(self.arrays['ctrl']) for i in indices):
            raise ValueError('Control index outside complete execution')
        new_indices=set(indices)-self.read_indices
        if new_indices and self.query_count >= 12:
            raise ValueError('New numerical query budget exhausted; cached indices remain readable: '+
                             json.dumps(self.state()))
        result=[]
        for i in indices:
            if i in self.sample_cache:
                result.append(self.sample_cache[i]);continue
            a=self.arrays
            row=dict(control_frame=i,source_s=float(a['reference_source_time_s'][i]),
                physics_s=float(a['time_s'][i]),command=a['ctrl'][i].tolist(),
                qpos=a['qpos'][i].tolist(),qvel=a['qvel'][i].tolist(),
                object_poses=self.errors['actual_object_poses'][i].tolist(),
                position_error_m=self.errors['position_error_m'][i].tolist(),
                rotation_error_rad=self.errors['rotation_error_rad'][i].tolist(),
                contacts=self.contacts[i] if self.contacts is not None else 'unavailable',
                geometry=snapshot(self.model,a['qpos'][i],self.active_hands,
                    getattr(self,'inspection_bindings',self.bindings)))
            self.read_indices.add(i);self.sample_cache[i]=row;result.append(row)
        if new_indices:
            self.query_count += 1
            write(self.output/f'query_{self.query_count:03d}.json',result)
        return dict(samples=result,reference_is_frozen=True,private_gt_used=False,
                    cached_only=not new_indices,evidence_state=self.state())

    def state(self):
        return dict(candidate=str(self.candidate),numerical_indices=sorted(self.read_indices),
            image_indices=sorted(self.image_indices),image_handles=sorted(self.images),
            new_numerical_queries_used=self.query_count,new_numerical_queries_remaining=12-self.query_count,
            unique_images_remaining=32-len(self.image_indices),cached_reads_free=True,
            note='Budgets and cached observations belong to this execution and persist across repair rounds.')

    def window_evidence(self,window,visible,*,cited=None):
        lo,hi=window; endpoint=len(self.arrays['ctrl'])-1
        if not 0<=lo<hi<=endpoint:raise ValueError('Window must belong to actual control timeline')
        # Evidence may be anywhere in these bounded phases; midpoint sampling
        # is only a useful default, never an exact-index admission criterion.
        regions={'before':(0,lo),'event':(lo,hi),'after':(hi,endpoint)}
        defaults={'before':max(0,lo-1),'event':(lo+hi)//2,'after':min(endpoint,hi+1)}
        observed=self.read_indices & set(visible)
        if cited is not None:observed &= set(cited)
        coverage={name:sorted(i for i in observed if a<=i<=b) for name,(a,b) in regions.items()}
        suggested=[]
        available=self.read_indices & self.image_indices
        for name,(a,b) in regions.items():
            choices=[i for i in available if a<=i<=b]
            suggested.append(min(choices,key=lambda i:abs(i-defaults[name])) if choices else defaults[name])
        return dict(window=window,phase_bounds=regions,coverage=coverage,
            missing_phases=[name for name,indices in coverage.items() if not indices],
            suggested_indices=sorted(set(suggested)),
            images_not_yet_seen=sorted(self.image_indices-set(visible)),evidence_state=self.state(),
            next_action='Call inspect_window(window), return state=working, then inspect the images in the next model request before proposing. Cite covered numerical indices.')

    def inspect_window(self,window):
        self.check()
        plan=self.window_evidence(window,self.image_indices)
        indices=plan['suggested_indices']
        if set(indices)-self.read_indices and self.query_count>=12:
            raise ValueError('No new numerical queries remain: '+json.dumps(plan))
        if len(self.image_indices|set(indices))>32:
            raise ValueError('No image capacity for this window: '+json.dumps(plan))
        images=self.inspect_video(indices)
        samples=self.inspect(indices)
        numerical_cached=samples.pop('cached_only',False)
        video_cached=images.pop('cached_only',False)
        samples.pop('evidence_state',None);images.pop('evidence_state',None)
        return dict(window=window,indices=indices,**samples,**images,
            cached_only=numerical_cached and video_cached,
            numerical_cached_only=numerical_cached,video_cached_only=video_cached,
            evidence_state=self.state(),
            next_action='Return state=working now. Newly prepared images are delivered to the next model request; only then propose_hypothesis with these evidence_indices.')

    def inspect_video(self, indices):
        import imageio.v2 as imageio
        from PIL import Image
        self.check()
        if not (self.media/'VIDEO_SOURCE.json').is_file():
            raise ValueError('Complete synchronized source/execution video is unavailable')
        if not 1 <= len(indices) <= 8 or len(self.image_indices | set(indices))>32:
            raise ValueError('Bounded comparison image budget exceeded')
        if any(type(i) is not int or not 0<=i<len(self.arrays['ctrl']) for i in indices):
            raise ValueError('Invalid control endpoint')
        v=json.loads((self.media/'VIDEO_SOURCE.json').read_text())
        if digest(self.media/'result.mp4') != v['video_sha256']:
            raise ValueError('Synchronized full video changed')
        if set(indices)<=self.image_indices:
            return dict(images=[self.images[f'comparison_{i:06d}']['record'] for i in indices],
                        full_video_retained=True,cached_only=True,evidence_state=self.state())
        times=np.asarray(v['render_times_s']);rows=[]
        with imageio.get_reader(self.media/'result.mp4') as reader:
            for i in indices:
                if type(i) is not int or not 0<=i<len(self.arrays['ctrl']):
                    raise ValueError('Invalid control endpoint')
                t=float(self.arrays['reference_source_time_s'][i])
                frame=int(np.argmin(np.abs(times-t)))
                handle=f'comparison_{i:06d}'
                if handle not in self.images:
                    path=self.output/f'{handle}.jpg'
                    Image.fromarray(reader.get_data(frame)).save(path,quality=92)
                    self.images[handle]=dict(path=path,record=dict(image_handle=handle,
                        image_sha256=digest(path),control_frame=i,source_s=t,
                        displayed_source_s=float(times[frame]),
                        kind='original_RGB_above_actual_archived_execution'))
                self.image_indices.add(i);rows.append(self.images[handle]['record'])
        return dict(images=rows,full_video_retained=True)

    def image_records(self): return [v['record'] for v in self.images.values()]
    def image_paths(self,handles): return [self.images[h]['path'] for h in handles]

    def public_selection(self, review):
        from .review_protocol import source_outcome
        return dict(physical_valid=bool(self.metrics['physical_valid']),
            source_review_passed=review.get('passed') if review is not None else None,
            source_review_outcome=source_outcome(review),
            mean_position_m=self.agreement['mean_position_m'],
            mean_rotation_rad=self.agreement['mean_rotation_rad'],
            official_task_success=None,private_gt_used=False)
