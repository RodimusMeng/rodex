"""Compact live reference state, avoiding archaeology through large joint arrays."""
from pathlib import Path
import json
from agent_retarget.common import digest,dump


def hand_carry(item,output):
    work=Path(item.get('hand_work') or Path(item['folder'])/'hand_refinement')
    session=work/'session'
    if not (session/'SESSION.json').is_file():
        from .program import ToolFeedbackError

        raise ToolFeedbackError('Hand review did not start. Restore its recorded construction carry before continuing.')
    from .hand_allocation import allocation
    from .session import continuous_refinement
    budget=allocation(session,extend_if_needed=continuous_refinement('reference'))
    files=[session/'SESSION.json',session/'SESSION_POLICY.json',item['adapter'].manifest,
           item['adapter'].motion_path,item['adapter'].geometry_path]
    value=dict(prior_session=str(session),input_sha256={str(p):digest(p) for p in files},
        source='Same evolving reference after interrupted hand work; no new candidate or perception',
        hand_arrays_preserved=True,source_clock_preserved=True,budgets_reset=False,
        authorized_additional_rounds=budget.get('automatic_additional_rounds',0),
        allocation=budget)
    dump(output,value);return output


def snapshot(prepared,scenes,*,model_round_limit):
    rows=[]
    for handle,item in prepared.items():
        work=Path(item.get('hand_work') or Path(item['folder'])/'hand_refinement')
        session=work/'session/SESSION.json';state=json.loads(session.read_text()) if session.is_file() else {}
        request=item.get('estimate_evidence')
        row=dict(reference_handle=handle,scene_handle=item['scene_handle'],
            motion_sha256=digest(item['adapter'].motion_path),geometry_sha256=digest(item['adapter'].geometry_path),
            hand_status=state.get('status'),hand_model_calls=state.get('model_calls'),
            hand_logical_rounds=len(state.get('rounds',[])),reference_accepted=False)
        if request:
            row['required_next']='Use revise_visual_estimate on this same candidate for an observed estimate error. Preserve hand edits and measured GT.'
            row['estimate_evidence']={k:request.get(k) for k in ('owner','object_ids','diagnosis','image_handles','owner_image_handles','required_next')}
        elif item.get('construction_carry') or item.get('grounding_pending'):
            row['required_next']='continue_grounded_reference on this SAME handle, retaining its hand state, observed images and original remaining allocation.'
            try:
                from .hand_allocation import allocation
                from .session import continuous_refinement
                current_session=work/'session'
                extra=0
                if not session.is_file() and item.get('construction_carry'):
                    carry=json.loads(Path(item['construction_carry']).read_text())
                    current_session=Path(carry['prior_session'])
                    extra=carry.get('authorized_additional_rounds',0)
                row['remaining_hand_allocation']={k:v for k,v in allocation(
                    current_session,extra_rounds=extra,
                    extend_if_needed=continuous_refinement('reference')).items() if k!='input_sha256'}
            except FileNotFoundError:
                row['remaining_hand_allocation']=dict(uninitialized=True,reason='Inspect the retained hand-stage initialization error; no second reference is authorized')
            except ValueError as exc:row['remaining_hand_allocation']=dict(exhausted=True,reason=str(exc))
        else:row['required_next']='Use current source-bound inspection and the native publication check; tool completion alone is not acceptance.'
        rows.append(row)
    scene_rows=[]
    from agent_retarget.rgbd.scene_geometry import check_path, check_summary
    for handle,path in scenes.items():
        path=Path(path)
        d=check_summary(path) if path.is_file() and check_path(path).is_file() else {}
        scene_rows.append(dict(scene_handle=handle,**d))
    return dict(single_evolving_reference=True,references=rows,scenes=scene_rows,
        declared_outer_round_limit=model_round_limit,physical_success=None,
        instruction='Use this live state before paging old preparation arrays. Geometry, hand reference and dynamics have separate authorities. Never prepare a second reference to escape an incomplete first one.')
