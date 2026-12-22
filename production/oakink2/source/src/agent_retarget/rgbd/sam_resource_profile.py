"""Host qualification for the measured 848x480 one-image spatial-prompt SAM call."""
import hashlib
import json
from pathlib import Path

def qualified_seed(config,module,arguments,bindings):
    if module!='agent_retarget.rgbd.segmentation' or not arguments or arguments[0]!='segment':
        return False
    identity=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if identity!='c93133c2739b5dde8a8bfe5583acab0cbc8387ed1e4879a43fc20cc8bd84fecf':
        return False
    args=list(map(str,arguments))
    if (len(args)!=11 or args[1::2]!=['--seeds','--checkpoint','--source','--bpe','--output']
            or args[4]!=config['checkpoint'] or args[6]!=config['source'] or args[8]!=config['bpe']):
        return False
    try:
        record=json.loads(Path(args[2]).read_bytes())
        objects=record['objects']
        return (record['schema']=='dex-observed-object-seeds-v1' and record['image_size']==[848,480]
                and len(objects)==1 and isinstance(objects[0]['point_prompts'],list)
                and 1<=len(objects[0]['point_prompts'])<=3
                and all(bindings.get(k)==v for k,v in config['input_sha256'].items()))
    except (OSError,ValueError,KeyError,TypeError):
        return False
