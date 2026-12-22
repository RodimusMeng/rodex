"""Retain the live static reference when a nested model stage is interrupted."""
from .program import ToolFeedbackError


class HandConstructionInterrupted(ToolFeedbackError):
    def __init__(self, adapter, parent, work, status):
        self.adapter,self.parent,self.work,self.status=adapter,parent,work,status
        super().__init__('Current hand reference retained with status '+str(status.get('status'))+'; inspect its remaining allocation and resume this same reference, not another preparation or perception run')


def run_retaining(runner,*,current,work,**kwargs):
    from pathlib import Path
    import json
    from agent_retarget.common import dump,digest
    def retained(status):
        adapter=current['adapter'];parent=Path(current['parent'])
        dump(Path(work)/'RETAINED_HAND_STATE.json',dict(bundle=str(adapter.bundle),
            prepared=str(parent),motion_sha256=digest(adapter.motion_path),
            geometry_sha256=digest(adapter.geometry_path),accepted=False,
            interrupted_session=str(kwargs['output']),status=status.get('status')))
        raise HandConstructionInterrupted(adapter,parent,Path(work),status)
    try:result=runner(**kwargs)
    except Exception:
        saved=Path(kwargs['output'])/'SESSION.json'
        if saved.is_file():
            status=json.loads(saved.read_text())
            if status.get('status')=='infrastructure_or_transport_error':retained(status)
        raise
    if result.get('status') in ('infrastructure_or_transport_error','budget_exhausted','no_actionable_progress'):
        retained(result)
    return result
