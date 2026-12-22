"""Require a provider count for the exact NV input, including schema and images."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

LIMIT = 269999

def limit_output(config, payload, opener, timeout):
    if config.provider!='nvidia' or config.model!='openai/openai/model-prior':
        return
    counted={k:v for k,v in payload.items() if k not in ('stream','store','max_output_tokens','prompt_cache_key')}
    encoded=json.dumps(counted,ensure_ascii=False,separators=(',',':')).encode()
    uid=hashlib.sha256(encoded).hexdigest()
    folder=config.profile_directory/'input_counts'
    folder.mkdir(mode=0o700,exist_ok=True)
    path=folder/(uid+'.json')
    if path.exists():
        record=json.loads(path.read_bytes())
        if record['input_sha256']!=uid:raise ValueError('Changed provider count receipt')
        tokens=record['input_tokens']
    else:
        endpoint=config.base_url+'/responses/input_tokens'
        request=urllib.request.Request(endpoint,data=encoded,headers={'Authorization':'Bearer '+config.key,'Content-Type':'application/json'},method='POST')
        with opener.open(request,timeout=min(60,timeout)) as response:
            if response.geturl()!=endpoint:raise ValueError('Unexpected input-count destination')
            reply=json.load(response)
        tokens=reply.get('input_tokens')
        if type(tokens) is not int or tokens<0:raise ValueError('Missing NV input token count')
        with NamedTemporaryFile(dir=folder,mode='w',delete=False) as out:
            json.dump(dict(input_sha256=uid,input_tokens=tokens),out)
        os.replace(out.name,path)
    budget=LIMIT-tokens
    if budget<1:
        raise ValueError(f'NV input uses {tokens} tokens. Read only the current object node, relevant images and changed evidence before retrying.')
    payload['max_output_tokens']=min(payload.get('max_output_tokens') or 65536,budget)
