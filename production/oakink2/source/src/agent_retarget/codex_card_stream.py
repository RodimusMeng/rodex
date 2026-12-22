"""Isolated Codex CLI app-server reader. Keep only byte counts until a completed answer."""
import hashlib,json,os,sys,subprocess,tempfile,time,shutil,threading,queue
from pathlib import Path
from agent_retarget.codex_prelude_transport import MODEL,private_dir,isolated_command
def infer(profile,prompt,images,output_schema,trace_dir,timeout=600):
 root=Path(__file__).resolve().parents[3]
 trace=Path(trace_dir);trace.mkdir(parents=True,exist_ok=False)
 auth=private_dir(private_dir(Path(profile))/'state')/'auth.json'
 assert not auth.is_symlink() and auth.is_file()
 cli=private_dir(root/'cli')
 binary=cli/'bin/codex'
 assert binary.is_file() and not binary.is_symlink() and MODEL=='model-current'
 start=time.monotonic()
 def elapsed():return round(time.monotonic()-start,3)
 status=dict(mode='codex_app_server_stdio',model=MODEL,wall_cap_s=None,idle_cap_s=timeout,received_bytes=0,events=[],timed_out=False,complete=False)
 def event(e,**d):
  row=dict(at_s=elapsed(),event=e,**d);status['events'].append(row)
  with (trace/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(row,flush=True)
 with tempfile.TemporaryDirectory(prefix='astra-card-',dir=trace) as tmp:
  base=Path(tmp); work=base/'input';state=base/'state'
  for p in (work,state):p.mkdir(mode=0o700)
  prefix,guest,exe,home=isolated_command(cli,work,binary,state)
  assert prefix
  cmd=prefix+['--ro-bind',str(auth),str(home/'auth.json'),str(exe),'app-server','--listen','stdio://']
  for feature in ('shell_tool','multi_agent','multi_agent_v2','skill_search','memories','apps','plugins'):cmd+=['--disable',feature]
  cmd+=['-c','web_search="disabled"','-c','skills.include_instructions=false','-c','forced_login_method="chatgpt"','-c','log_dir="/tmp/codex-log"']
  env={k:os.environ[k] for k in ('LANG','LC_ALL','PATH','TZ') if k in os.environ}
  env.update(CODEX_HOME=str(home),CODEX_SQLITE_HOME='/tmp/codex-db')
  env['PATH']='/runtime:/usr/bin:/bin'
  request=[dict(type='text',text=prompt)]
  hashes=[]
  for i,p in enumerate(images):
   dst=work/(str(i)+Path(p).suffix);shutil.copyfile(p,dst)
   hashes.append(hashlib.sha256(dst.read_bytes()).hexdigest())
   request.append(dict(type='localImage',path=str(guest/dst.name)))
  meta=dict(model=MODEL,images=hashes,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),schema_sha256=hashlib.sha256(json.dumps(output_schema,sort_keys=True).encode()).hexdigest())
  (trace/'REQUEST.json').write_text(json.dumps(meta,indent=2))
  with (trace/'errors.log').open('xb') as err:
   proc=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,cwd=work)
   q=queue.Queue()
   def pump():
    for line in proc.stdout:q.put(line)
    q.put(None)
   threading.Thread(target=pump,daemon=True).start()
   def send(method,params,idx=None):
    body=dict(method=method,params=params)
    if idx:body['id']=idx
    proc.stdin.write((json.dumps(body)+'\n').encode());proc.stdin.flush()
   try:
    send('initialize',dict(clientInfo=dict(name='oakink_prelude_eval',version='1.0')),1)
    last=elapsed();last_log=-30;thread=None;turn=None;answer=None;usage=None;finished=False
    while not finished:
     left=timeout-(elapsed()-last)
     if left<=0:status['timed_out']=True;raise TimeoutError('No completed turn within isolated activity limits')
     try:line=q.get(timeout=min(30,left))
     except queue.Empty:continue
     if line is None:raise RuntimeError('Codex stream ended before a completed turn')
     r=json.loads(line);m=r.get('method');p=r.get('params') or {}
     if 'error' in r:raise ValueError(str(r['error'].get('message'))[:220])
     if m and 'id' in r:raise ValueError('No tool or permission requests in the author turn')
     if r.get('id')==1:
      send('initialized',{})
      send('thread/start',dict(model=MODEL,ephemeral=True,cwd=str(guest),approvalPolicy='never',sandbox='read-only'),2)
     elif r.get('id')==2:
      item=r['result'];thread=item['thread']['id'];assert item['model']==MODEL
      event('thread_ready')
      send('turn/start',dict(threadId=thread,input=request,model=MODEL,outputSchema=output_schema),3)
     elif r.get('id')==3:
      turn=r['result']['turn']['id'];event('turn_started')
     elif m in ('item/agentMessage/delta','item/completed','turn/completed','thread/tokenUsage/updated'):
      if p.get('threadId')!=thread:raise ValueError('different thread')
      if m=='turn/completed':
       if p['turn']['id']!=turn or p['turn']['status']!='completed':raise ValueError('incomplete model turn')
       finished=True;event('turn_completed')
       continue
      if p.get('turnId')!=turn:raise ValueError('different turn')
      if m=='item/agentMessage/delta':
       n=len(p['delta'].encode());status['received_bytes']+=n
       if n:last=elapsed()
       if elapsed()-last_log>=25:
        event('answer_bytes',total=status['received_bytes']);last_log=elapsed()
      elif m=='thread/tokenUsage/updated':
       u=p['tokenUsage']['total']
       usage=dict(input_tokens=u['inputTokens'],cached_input_tokens=u['cachedInputTokens'],output_tokens=u['outputTokens'],reasoning_output_tokens=u['reasoningOutputTokens'])
      elif m=='item/completed':
       typ=p['item']['type']
       if typ=='agentMessage':
        answer=p['item']['text'];event('message_completed',size=len(answer.encode()))
       elif typ not in ('reasoning','contextCompaction','userMessage'):raise ValueError('unexpected author activity: '+typ)
     elif m=='error' and not p.get('willRetry'):raise ValueError('transport error, no new request')
    if not answer:raise ValueError('Missing completed answer')
    status.update(complete=True,usage=usage,final_sha256=hashlib.sha256(answer.encode()).hexdigest())
    (trace/'SEALED_OUTPUT.txt').write_text(answer)
    return dict(transport=status,text=answer,raw_response=dict(thread_id=thread,model=MODEL,usage=usage,image_sha256=hashes),latency_s=elapsed())
   finally:
    proc.stdin.close()
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
     proc.terminate()
     try:proc.wait(timeout=3)
     except subprocess.TimeoutExpired:proc.kill();proc.wait()
    status.update(subprocess_wall_s=elapsed())
    (trace/'TRANSPORT.json').write_text(json.dumps(status,indent=2))
