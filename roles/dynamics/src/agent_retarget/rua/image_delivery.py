"""Bound visual evidence dispatch while retaining accumulated receipt authority."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from agent_retarget.common import digest, dump
from .program import Tool, ToolFeedbackError


MAX_ATTACHMENTS = 15
POLICY = dict(version='incremental-stage-images-v1', maximum_attachments=MAX_ATTACHMENTS,
              previous_images='explicit one-round requests only',
              automatic_attachment='new unique bytes only', receipts_retained=True)


def verify_received_images(receipt_path):
    """Return the exact image records in one successful, sealed model request."""
    model = receipt_path.parent
    receipt = json.loads(receipt_path.read_text())
    attachments = model/'ATTACHED_IMAGES.json'
    if (receipt.get('successful_model_response') is not True
            or digest(attachments) != receipt['attachment_sha256']
            or digest(model/'call.json') != receipt['call_sha256']):
        raise ValueError('Retained image delivery receipt changed')
    rows = [item['record'] for item in json.loads(attachments.read_text())['images']]
    if [row['image_handle'] for row in rows] != receipt['image_handles']:
        raise ValueError('Retained received image handles changed')
    return rows


def retained_completed_images(model, saved):
    # A completed original model/program has already received these images.
    # Verify its immutable receipt before registration; never reread retired pixels
    # or turn current inventory metadata into a second model request.
    model=Path(model)
    seen=verify_received_images(model/'RECEIVED_IMAGES.json')
    expected=saved.get('attached_images',saved.get('context',{}).get('attached_images',[]))
    if seen!=expected:
        raise ValueError('Original input and successful image receipt disagree')
    attachment=json.loads((model/'ATTACHED_IMAGES.json').read_bytes())
    paths=[row['path'] for row in attachment['images']]
    if len(paths)!=len(seen):
        raise ValueError('Original image attachment list differs')
    dispatch=json.loads((model/'IMAGE_DELIVERY.json').read_bytes())
    return seen, paths, dispatch


def registered_observation_key(row):
    if row.get('kind')!='registered_source_camera_actual':
        return None
    required=('image_sha256','original_frame','source_time_s','source_camera_id','source_image_sha256','calibration','state_basis')
    if not all(k in row for k in required):
        return None
    return json.dumps({k:v for k,v in row.items() if k not in ('image_handle','actual_archive_sha256','actual_model_sha256')},
                      sort_keys=True,separators=(',',':'),ensure_ascii=False)


class ImageDelivery:
    def __init__(self, root, inventory, paths=None):
        self.root = Path(root)
        self.inventory = inventory
        self.paths = paths
        self.received = {}
        self.counts = Counter()
        self.observed_registered=set()
        self.requested = []

    def records(self):
        records = {}
        for row in self.inventory():
            handle = row['image_handle']
            if (handle in records and row != records[handle]) or (
                    handle in self.received and row != self.received[handle]):
                raise ValueError('Stage image handle was reused for different evidence')
            records[handle] = row
        return records

    def receive(self, rows):
        handles = set()
        for row in rows:
            handle = row['image_handle']
            if handle in self.received and row != self.received[handle]:
                raise ValueError('Successful image receipts disagree for one handle')
            self.received[handle] = row
            self.counts[row['image_sha256']] += 1
            key=registered_observation_key(row)
            if key is not None:self.observed_registered.add(key)
            handles.add(handle)
        self.requested = [handle for handle in self.requested if handle not in handles]

    def restore_round(self, model):
        receipt_path = model/'RECEIVED_IMAGES.json'
        if not receipt_path.is_file():
            # Failed/incomplete delivery must never acquire evidence authority.
            return
        self.receive(verify_received_images(receipt_path))

    def restore_queue(self, previous):
        path = Path(previous)/'IMAGE_RECALL_QUEUE.json'
        if path.is_file():
            self.requested = json.loads(path.read_text())['handles']
            if (not isinstance(self.requested,list) or len(self.requested)>MAX_ATTACHMENTS
                    or any(not isinstance(handle,str) for handle in self.requested)):
                raise ValueError('Saved image recall exceeds the stage attachment limit')

    def restore(self, previous, completed_rounds, *, parallel=False):
        from .session_continuation import round_folders

        folders = round_folders(previous, range(completed_rounds))
        if parallel:
            def read_receipt(folder):
                path = folder/'model'/'RECEIVED_IMAGES.json'
                return verify_received_images(path) if path.is_file() else ()

            with ThreadPoolExecutor(max_workers=6) as workers:
                for rows in workers.map(read_receipt, folders):
                    self.receive(rows)
        else:
            for folder in folders:
                self.restore_round(folder/'model')
        self.restore_queue(previous)

    def exact(self, rows):
        records = {**self.received,**self.records()}
        if any(records.get(row['image_handle']) != row for row in rows):
            raise ValueError('Retry images differ from original request')
        if len(rows) > MAX_ATTACHMENTS or len({row['image_sha256'] for row in rows}) != len(rows):
            raise ValueError('Archived request exceeds the current image budget; use a new bounded session')
        return rows

    def already_observed(self,row):
        key=registered_observation_key(row)
        return key in self.observed_registered if key is not None else bool(self.counts[row['image_sha256']])

    def select(self, preferred=()):
        records = self.records()
        plan = []
        included = set()
        for handle in self.requested:
            row = records.get(handle,self.received.get(handle))
            if row is None:
                continue
            sha = row['image_sha256']
            if sha in included:
                continue
            plan.append(row)
            included.add(sha)
        for handle in preferred:
            row = records.get(handle)
            if row and len(plan) < MAX_ATTACHMENTS:
                sha = row['image_sha256']
                if sha not in included and not self.already_observed(row):
                    plan.append(row)
                    included.add(sha)
        groups = {}
        loose = []
        for row in records.values():
            sha = row['image_sha256']
            if sha in included or self.already_observed(row):
                continue
            group = row.get('delivery_group')
            (groups.setdefault(group,[]) if group else loose).append(row)
            included.add(sha)
        for group in groups.values():
            if len(group)>MAX_ATTACHMENTS:
                raise ValueError('One image delivery group exceeds the stage attachment limit')
            if len(plan)+len(group)<=MAX_ATTACHMENTS:
                plan.extend(group)
        plan.extend(loose[:MAX_ATTACHMENTS-len(plan)])
        return plan

    def describe(self, attached):
        records = self.records()
        delivered = {row['image_sha256'] for row in attached}
        fresh = {row['image_handle'] for row in records.values() if not self.already_observed(row)}
        recalled = sum(bool(self.counts[sha]) for sha in delivered)
        result = dict(maximum_attachments=MAX_ATTACHMENTS, attached=len(attached),
                    new_attachments=len(attached)-recalled, explicit_recall_attachments=recalled,
                    previously_received_handles=len(self.received), pending_new_images=len(fresh-{row['image_handle'] for row in attached}))
        queued = {row['image_handle'] for row in attached}
        repeated = [handle for handle, row in records.items() if handle not in self.received
                    and handle not in queued and self.already_observed(row)]
        if repeated:
            result['current_handles_with_previous_pixels'] = repeated[:MAX_ATTACHMENTS]
            result['recall_current_handles'] = ('These current handles reproduce already seen pixels. '
                'Registered actual comparisons with matching source frame and camera are bound to the observed pixels automatically. '
                'Request an explicit recall only if you need to reconsider the picture.')
        return result

    def accepted_evidence(self):
        return list(self.received.values())

    def catalogue(self, offset, limit):
        current=self.records()
        entries = list({**self.received,**current}.values())
        def public(row):
            return dict({name: row[name] for name in ('image_handle','kind','frame_index','frame_indices',
                        'source_time_s','source_version','reference_version','delivery_group') if name in row},
                        received=row['image_handle'] in self.received,
                        current_inventory=row['image_handle'] in current)
        rows = [public(row) for row in entries[offset:offset+limit]]
        result = dict(images=rows,total=len(entries),next_offset=offset+limit if offset+limit<len(entries) else None)
        if offset == 0 and len(current) > sum(row['current_inventory'] for row in rows):
            result['current_inventory_count'] = len(current)
            result['current_images'] = [public(row) for row in list(current.values())[:limit]]
        return result

    def request(self, handles):
        current = self.records()
        records = {**self.received,**current}
        joined = list(dict.fromkeys([*self.requested, *handles]))
        if not set(handles) <= records.keys():
            raise ToolFeedbackError('Choose image handles in the current stage catalogue')
        retained=[handle for handle in handles if handle not in current]
        if retained:
            try:
                paths=self.paths(retained) if self.paths is not None else []
                if len(paths)!=len(retained) or any(digest(path)!=records[handle]['image_sha256']
                                                   for path,handle in zip(paths,retained)):
                    raise ValueError('Retained image identity differs')
            except (KeyError, OSError, ValueError) as exc:
                raise ToolFeedbackError('Selected historical pixels are no longer available to this stage') from exc
        joined = [handle for handle in joined if handle in records]
        by_pixels = {}
        for handle in joined:
            by_pixels.setdefault(records[handle]['image_sha256'], []).append(handle)
        selected = [group[0] for group in by_pixels.values()]
        if len(selected)>MAX_ATTACHMENTS:
            raise ToolFeedbackError(f'The next request would contain {len(selected)} distinct images including earlier queued handles. '
                                    f'At most {MAX_ATTACHMENTS} images can be attached per round.')
        self.requested = selected
        self.save_queue()
        omitted = {handle: group[0] for group in by_pixels.values() for handle in group[1:]}
        result = dict(queued=[handle for handle in handles if handle in selected], previous_receipts_retained=True)
        if omitted:
            result.update(omitted_identical_pixels=omitted,
                          evidence_note='Only the queued handle gets a new receipt. '
                          'If a separate exact-version handle is needed, request it alone on a later round.')
        return result

    def save_queue(self):
        dump(self.root/'IMAGE_RECALL_QUEUE.json',dict(handles=self.requested))

    def tools(self):
        def schema(properties):
            return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
        result = dict(type='object')
        return [Tool('stage_image_catalogue','Page current stage image handles without attaching any pixels.',
                     self.catalogue,schema(dict(offset=dict(type='integer',minimum=0),
                     limit=dict(type='integer',minimum=1,maximum=24))),result),
                Tool('request_stage_images','Explicitly attach selected current image handles once in the next round. Use for a specific visual comparison or a tool that needs pixels on the current request.',
                     self.request,schema(dict(handles=dict(type='array',minItems=1,maxItems=MAX_ATTACHMENTS,
                     uniqueItems=True,items=dict(type='string',minLength=1)))),result)]
