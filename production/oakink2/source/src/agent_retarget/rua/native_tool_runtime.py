"""Provider-neutral tool calls for a versioned RUA stage.

Only registered Tool objects are executable. The caller owns request charging,
image delivery, stage acceptance, and the identity of each admitted turn.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time

from agent_retarget.common import dump
from .program import Tool, ToolFeedbackError, current_tool_call


RECEIPT_TOOL = 'read_native_tool_receipt'
RECEIPT_SCHEMA = {
    'type':'object', 'additionalProperties':False, 'required':['handle'],
    'properties': {
        'handle':{'type':'string','pattern':'^[a-f0-9]{64}$'},
        'path':{'type':'string','maxLength':400},
        'offset':{'type':'integer','minimum':0},
        'limit':{'type':'integer','minimum':1,'maximum':2048},
    },
}
RECEIPT_DESCRIPTION = 'Recover a saved tool receipt from this stage. Use its receipt handle and a JSON pointer to the needed value.'


def signature(value):
    return hashlib.sha256(json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def public_error(error):
    message = re.sub(r'(?<![\w])/[A-Za-z0-9_.~-]+[^\s]*', '<private-artifact>', str(error))
    return re.sub(r'[A-Za-z]:\\[^\s]+', '<private-artifact>', message)[:1000]


class ToolRuntime:
    def __init__(self, root, scope, tools, current_state, *, max_inline_bytes=48_000):
        self.root = Path(root)
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.tools = {tool.name:tool for tool in tools}
        if (len(self.tools)!=len(tools) or RECEIPT_TOOL in self.tools or not {'case','stage','role'} <= scope.keys()
                or any(not isinstance(value,str) or not value for value in scope.values())):
            raise ValueError('A native stage needs an exact scope and a unique registered tool catalog.')
        self.current_state = current_state
        self.max_inline_bytes = max_inline_bytes
        self.scope = dict(scope)
        record = dict(scope=self.scope,tools_sha256=signature([t.public() for t in tools]),
                      receipt_tool_sha256=signature(dict(schema=RECEIPT_SCHEMA,description=RECEIPT_DESCRIPTION)))
        with (self.root/'catalog.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            saved = self.root/'CATALOG.json'
            if saved.is_file() and json.loads(saved.read_text()) != record:
                raise ValueError('The native tool stage scope or catalog changed.')
            if not saved.is_file():
                dump(saved,record)

    def descriptors(self):
        return [dict(name=tool.name, description=tool.description, inputSchema=tool.arguments)
                for tool in self.tools.values()] + [
                    dict(name=RECEIPT_TOOL,description=RECEIPT_DESCRIPTION,inputSchema=RECEIPT_SCHEMA)]

    def admitted_turn(self, turn):
        """The stage runner invokes this only after its transport accepts the turn."""
        if not isinstance(turn,str) or not turn:
            raise ValueError('Bind the exact model turn before dispatch.')
        return ToolTurn(self,turn)


class ToolTurn:
    def __init__(self, runtime, turn):
        self.runtime, self.turn = runtime, turn

    def dispatch(self, call_id, name, arguments):
        rt = self.runtime
        if not isinstance(call_id,str) or not call_id or len(call_id)>256:
            return dict(ok=False,status='invalid_call_id')
        if not isinstance(name,str) or (name not in rt.tools and name!=RECEIPT_TOOL):
            return dict(ok=False,status='unknown_tool',
                        next='Read the current registered tool catalog.')
        if not isinstance(arguments,dict):
            return dict(ok=False,status='invalid_arguments',next='Send a JSON object matching the tool definition.')
        if name==RECEIPT_TOOL:
            reader = Tool(name,RECEIPT_DESCRIPTION,self.read,RECEIPT_SCHEMA,dict(type='object'))
            try:
                return dict(ok=True,status='ok',value=reader.invoke([],arguments))
            except ToolFeedbackError as error:
                return dict(ok=False,status='tool_feedback',error=public_error(error))
        try:
            fingerprint = signature(dict(tool=name,arguments=arguments))
        except (ValueError,TypeError):
            return dict(ok=False,status='invalid_arguments',next='Use finite values and JSON-compatible arguments.')
        key = signature(dict(scope=rt.scope,turn=self.turn,call=call_id))
        receipt = rt.root/f'{key}.json'
        with (rt.root/f'{key}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if receipt.is_file():
                old = json.loads(receipt.read_text())
                if old['request_sha256'] != fingerprint:
                    return dict(ok=False,status='call_id_conflict')
                if old.get('state') != 'complete':
                    return dict(ok=False,status='needs_reconciliation',receipt=key,
                                next='Read the recorded stage state and active command receipts before retrying.')
                return self._bounded(dict(old['feedback'],receipt=key,reused=True,reference=old['reference']))
            record = dict(state='started',turn=self.turn,call=call_id,tool=name,
                          request_sha256=fingerprint,reference=rt.current_state())
            dump(receipt,record)
            trace = dict(name=name,kwargs=arguments,timing_s={})
            token = current_tool_call.set(trace)
            started = time.monotonic()
            try:
                value = rt.tools[name].invoke([],arguments)
                feedback = dict(ok=True,status='ok',value=value)
                json.dumps(feedback,allow_nan=False)
            except ToolFeedbackError as error:
                feedback = dict(ok=False,status='tool_feedback',error=public_error(error))
            except Exception as error:
                # The side effect may have happened. Keep the started receipt
                # for reconciliation and stop this host adapter from retrying.
                dump(receipt,dict(record,error_type=type(error).__name__))
                raise
            finally:
                current_tool_call.reset(token)
            elapsed = time.monotonic()-started
            dump(receipt,dict(record,state='complete',feedback=feedback,timing_s=trace['timing_s'],
                              dispatches=trace.get('dispatches',[]),wall_s=elapsed))
        result = dict(feedback,receipt=key,reused=False,reference=record['reference'])
        return self._bounded(result)

    def _bounded(self,result):
        if len(json.dumps(result,ensure_ascii=False,allow_nan=False).encode())<=self.runtime.max_inline_bytes:
            return result
        return {key:value for key,value in result.items() if key!='value'} | {
            'status':'retained_output','next':f'Call {RECEIPT_TOOL} with the receipt handle and a JSON pointer.'}

    def read(self, handle, path='', offset=0, limit=256):
        if not re.fullmatch('[a-f0-9]{64}',handle):
            raise ToolFeedbackError('Choose a receipt emitted by a native tool.')
        path_on_disk = self.runtime.root/f'{handle}.json'
        if not path_on_disk.is_file():
            raise ToolFeedbackError('That tool receipt is unavailable in this stage.')
        from .history import reader
        receipt = json.loads(path_on_disk.read_text())
        public = {key:receipt[key] for key in ('state','tool','turn','reference','feedback','wall_s','timing_s') if key in receipt}
        return reader([public]).invoke([],dict(round_index=0,path=path,offset=offset,limit=limit))

    def app_server_reply(self, message, thread):
        params = message.get('params') or {}
        if (message.get('method')!='item/tool/call' or params.get('threadId')!=thread
                or params.get('turnId')!=self.turn or params.get('namespace') is not None):
            value = dict(ok=False,status='unbound_call')
        else:
            value = self.dispatch(params.get('callId'),params.get('tool'),params.get('arguments'))
        return dict(id=message['id'],result=dict(success=value['ok'],
                    contentItems=[dict(type='inputText',text=json.dumps(value,ensure_ascii=False))]))
