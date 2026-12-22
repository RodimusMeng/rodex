"""Move witnessed image bytes across RUA1 owners without re-observation.

Namespaces are local to each workbench. Never resolve an inner handle using an
outer broker just because its spelling matches. Preserve raw/generated kinds,
source time, camera IDs and reference versions; transfer confers no approval.
"""
from pathlib import Path
import hashlib,json,shutil
from agent_retarget.common import digest,dump


def packet_from_receipts(seen, paths, handles, *, receipts, source_version):
    """Bind each image to the successful turn that actually delivered it."""
    from .image_delivery import verify_received_images

    by_handle = {row['image_handle']:row for row in seen}
    if not handles or not set(handles) <= by_handle.keys():
        raise ValueError('Choose source evidence already received by this role')
    retained = {}
    wanted = set(handles)
    for receipt in receipts:
        receipt = Path(receipt).resolve()
        for row in _received_from(receipt,verify_received_images):
            handle = row['image_handle']
            if handle in wanted and by_handle[handle] == row:
                retained[handle] = receipt
                wanted.remove(handle)
        if not wanted:
            break
    if wanted:
        raise ValueError('No successful delivery receipt for source evidence: '+', '.join(sorted(wanted)))
    resolved = paths(handles)
    if len(resolved) != len(handles):
        raise ValueError('Source image broker returned incomplete evidence')
    rows = []
    for handle, path in zip(handles, resolved, strict=True):
        path, receipt = Path(path).resolve(), retained[handle]
        row = by_handle[handle]
        if digest(path) != row['image_sha256']:
            raise ValueError('Witnessed image bytes changed')
        rows.append(dict(path=str(path),record=row,receipt=str(receipt),receipt_sha256=digest(receipt)))
    return dict(schema='dex-witnessed-image-handoff-v2',source_version=source_version,images=rows,
                observation_queries_added=0,reference_accepted=False)


def _received_from(receipt, verify):
    rows = verify(receipt)
    call = json.loads((receipt.parent/'call.json').read_text())
    if digest(receipt.parent/'input.json') != call['input_sha256']:
        raise ValueError('Source model input changed')
    return rows


def packet(seen,paths,handles,*,witness_input,source_version):
    by_handle={r['image_handle']:r for r in seen}
    if not handles or not set(handles)<=set(by_handle):raise ValueError('Transfer only images actually received by this model request')
    witness_input=Path(witness_input).resolve();public=json.loads(witness_input.read_text())
    received=public.get('attached_images',public.get('context',{}).get('attached_images',[]))
    received={r['image_handle']:r for r in received}
    rows=[];resolved=paths(handles)
    if len(resolved)!=len(handles):raise ValueError('Source image broker returned incomplete evidence')
    for handle,path in zip(handles,resolved):
        row=by_handle[handle];path=Path(path).resolve()
        if (received.get(handle)!=row or digest(path)!=row['image_sha256']):
            raise ValueError('Witnessed image record/bytes differ from the actual input')
        rows.append(dict(path=str(path),record=row))
    return dict(schema='dex-witnessed-image-handoff-v1',witness_input=str(witness_input),witness_input_sha256=digest(witness_input),
        source_version=source_version,images=rows,observation_queries_added=0,reference_accepted=False)


def owner_handoff(adapter,*,reason,procedure=None,measurements=()):
    """Return corrected state AND its reasoning/measurements to the hand owner."""
    evidence=None;correction=None
    if procedure is not None and Path(procedure).exists():
        raw=json.loads(Path(procedure).read_text());evidence=raw.get('evidence_packet')
        correction=dict(path=str(Path(procedure).resolve()),sha256=digest(procedure),entry=raw['entry'])
    binding=adapter.record.get('additional_original_inputs',{}).get('calibrated_observation_source.json')
    measured=[]
    for path in measurements:
        value=json.loads(Path(path).read_text())
        if binding is None or value.get('input_binding_sha256')!=digest(binding):
            raise ValueError('Owner measurements use a different original camera binding')
        measured.append(dict(path=str(Path(path).resolve()),sha256=digest(path),value=value))
    return dict(schema='dex-owner-correction-handoff-v1',reason=reason,correction=correction,evidence_packet=evidence,
        measurements=measured,current_reference=dict(bundle=str(adapter.bundle),motion_sha256=digest(adapter.motion_path),
            geometry_sha256=digest(adapter.geometry_path),scene_sha256=digest(adapter.scene/'model.mjb')),
        reference_accepted=False,current_event_recheck_required=True,budgets_reset=False)


class EvidenceBridge:
    def __init__(self,root):
        self.root=Path(root);self.rows={};self.received=set()
        path=self.root/'BRIDGE.json'
        if path.exists():
            value=json.loads(path.read_text());self.rows=value['images'];self.received=set(value['received'])
            self.paths(list(self.rows))

    def adopt(self,value):
        from .image_delivery import verify_received_images

        version=value.get('schema')
        if version not in ('dex-witnessed-image-handoff-v1','dex-witnessed-image-handoff-v2'):
            raise ValueError('Explicit witnessed image packet required')
        if version.endswith('v1'):
            witness=Path(value['witness_input'])
            if digest(witness)!=value['witness_input_sha256']:raise ValueError('Source model input changed')
            public=json.loads(witness.read_text())
            witnesses={witness:public.get('attached_images',public.get('context',{}).get('attached_images',[]))}
        else:
            witnesses={}
        aliases={}
        for item in value['images']:
            row=item['record'];path=Path(item['path'])
            if version.endswith('v2'):
                receipt=Path(item['receipt'])
                if digest(receipt)!=item['receipt_sha256']:
                    raise ValueError('Source image delivery receipt changed')
                witness=receipt.parent/'input.json'
                if witness not in witnesses:
                    witnesses[witness]=_received_from(receipt,verify_received_images)
            if row not in witnesses[witness] or digest(path)!=row['image_sha256']:
                raise ValueError('Transferred evidence was not the witnessed source image')
            key=hashlib.sha256((str(witness.resolve())+'\0'+row['image_handle']+'\0'+row['image_sha256']).encode()).hexdigest()
            alias='owner_evidence_'+key[:24];aliases[row['image_handle']]=alias
            if alias in self.rows:continue
            output=self.root/'images'/(key+path.suffix);output.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,output)
            if digest(output)!=row['image_sha256']:raise ValueError('Cross-owner image copy changed bytes')
            record=dict(row,image_handle=alias,origin_handle=row['image_handle'],origin_model_input_sha256=digest(witness),
                handoff_source_version=value['source_version'],cross_owner_transfer=True)
            self.rows[alias]=dict(path=str(output),record=record,source_model_input=str(witness))
        self.save();return aliases

    def save(self):
        dump(self.root/'BRIDGE.json',dict(schema='dex-owner-evidence-bridge-v1',images=self.rows,received=sorted(self.received),
            observation_queries_added=0,reference_accepted=False))

    def records(self):return [r['record'] for h,r in self.rows.items() if h not in self.received]

    def paths(self,handles):
        result=[]
        for handle in handles:
            row=self.rows[handle];path=Path(row['path'])
            if digest(path)!=row['record']['image_sha256']:raise ValueError('Owner evidence bytes changed')
            result.append(path)
        return result

    def mark_received(self,seen):
        for row in seen:
            handle=row['image_handle']
            if handle in self.rows:
                if row!=self.rows[handle]['record']:raise ValueError('Owner received a different image')
                self.received.add(handle)
        self.save()
