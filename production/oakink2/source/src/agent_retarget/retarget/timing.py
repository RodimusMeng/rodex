"""One monotone source clock for both hands and every object; never skip a phase."""
from dataclasses import dataclass
import math
import numpy as np
from .conditioning import ObjectConditioning


def speed(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not .25<=value<=2:
        raise ValueError('Reference speed factor must be finite within [0.25,2]')
    return float(value)


@dataclass(frozen=True)
class ReferenceTiming:
    source_knots: np.ndarray
    execution_knots: np.ndarray

    @property
    def duration_s(self):return float(self.execution_knots[-1])

    @property
    def identity(self):return bool(np.allclose(self.source_knots,self.execution_knots,atol=1e-12,rtol=0))

    def source_at(self,physical_time):
        return np.interp(physical_time,self.execution_knots,self.source_knots)

    def execution_at(self,source_time):
        values=np.asarray(source_time,dtype=float)
        result=np.interp(values,self.source_knots,self.execution_knots)
        # Preserve half-open official stage endpoints just beyond the last sample.
        return np.where(values>self.source_knots[-1],self.execution_knots[-1]+
            (values-self.source_knots[-1])*(np.diff(self.execution_knots)[-1]/np.diff(self.source_knots)[-1]),result)

    def stages(self,original):
        if self.identity:return original
        mapped=[]
        for row in original:
            out=dict(row,original_source_start_s=row['source_start_s'],original_source_end_s=row['source_end_s'],
                source_start_s=float(self.execution_at(row['source_start_s'])),source_end_s=float(self.execution_at(row['source_end_s'])))
            if 'role_intervals_source_s' in row:
                out['original_role_intervals_source_s']=row['role_intervals_source_s']
                out['role_intervals_source_s']={side:None if interval is None else self.execution_at(interval).tolist()
                    for side,interval in row['role_intervals_source_s'].items()}
            mapped.append(out)
        return mapped

    def packet(self):
        return dict(source_knots_s=self.source_knots.tolist(),execution_knots_s=self.execution_knots.tolist(),
            speed_factors=(np.diff(self.source_knots)/np.diff(self.execution_knots)).tolist(),
            common_clock_for_all_hands_objects=True,source_endpoint_preserved=True)

    @classmethod
    def build(cls,duration,stages,global_speed=1.,phase_speeds=None):
        global_speed=speed(global_speed);phase_speeds=phase_speeds or {}
        known={f'stage_{i:03d}':row for i,row in enumerate(stages)}
        if not isinstance(phase_speeds,dict) or not set(phase_speeds)<=set(known):raise ValueError('Unknown stage speed identity')
        phase_speeds={key:speed(value) for key,value in phase_speeds.items()}
        knots={0.,float(duration)}
        for key in phase_speeds:
            knots.update(float(np.clip(known[key][name],0,duration)) for name in ('source_start_s','source_end_s'))
        source=np.array(sorted(knots))
        if len(source)<2 or not np.isfinite(source).all() or duration<=0:raise ValueError('Invalid canonical source duration')
        rates=[]
        for a,b in zip(source[:-1],source[1:]):
            midpoint=(a+b)/2
            active=[value for key,value in phase_speeds.items() if known[key]['source_start_s']<=midpoint<known[key]['source_end_s']]
            # Overlapping hand operations share the most conservative requested speed.
            rates.append(min(active) if active else global_speed)
        execution=np.r_[0.,np.cumsum(np.diff(source)/np.asarray(rates))]
        return cls(source,execution)


def validate_conditioning(payload,object_ids,stages,duration,default_replan_interval):
    allowed={'object_priorities','reference_timing','replan_interval_s','geometry_objective','grasp_refinement','interaction_trajectories'}
    if not isinstance(payload,dict) or not set(payload)<=allowed:raise ValueError('Unknown implemented conditioning field')
    if 'interaction_trajectories' in payload:
        from .interaction_trajectory import validate_programs
        validate_programs(payload['interaction_trajectories'],stages,duration)
        for action in payload['interaction_trajectories']:
            if action['anchor_object_id'] not in set(map(str,object_ids)):raise ValueError('Trajectory anchor lacks source geometry/trajectory')
        trajectory_hands={action['hand'] for action in payload['interaction_trajectories']}
        if any(action['hand'] in trajectory_hands for action in payload.get('grasp_refinement',[])):
            raise ValueError('Choose either absolute trajectories or legacy offsets for a hand, not competing proposals')
    if 'grasp_refinement' in payload:
        from .grasp_reference import validate_grasp_recipe
        validate_grasp_recipe(payload['grasp_refinement'],stages)
        for action in payload['grasp_refinement']:
            if action.get('anchor_object_id') not in set(map(str,object_ids)):raise ValueError('Grasp anchor lacks source geometry/trajectory')
    if 'geometry_objective' in payload:
        geometry=payload['geometry_objective']
        if not isinstance(geometry,dict) or set(geometry)!={'surface_weight','distance_weight'}:raise ValueError('Unknown implemented geometry tool')
        for value in geometry.values():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=2:
                raise ValueError('Agent geometry weights must be finite within [0,2]')
    priorities=ObjectConditioning.from_json({'object_priorities':payload.get('object_priorities',{})},object_ids).priorities
    timing=payload.get('reference_timing',{})
    if not isinstance(timing,dict) or not set(timing)<={'global_speed_factor','phase_speed_factors'}:raise ValueError('Unknown reference timing field')
    mapping=ReferenceTiming.build(duration,stages,timing.get('global_speed_factor',1.),timing.get('phase_speed_factors',{}))
    interval=payload.get('replan_interval_s',default_replan_interval)
    if isinstance(interval,bool) or not math.isfinite(float(interval)) or interval<=0 or interval not in (.1,.2,.4,default_replan_interval):raise ValueError('Replan interval must be an implemented option or the frozen host default')
    return priorities,mapping,float(interval)
