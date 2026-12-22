"""Recognize existing program interfaces. No Python from the Library is executed here.
Unrecognized or indirect access retains the original, fully editable program contract.
"""
import ast
import json
import re
from functools import lru_cache
from pathlib import Path

def _root(x,name):
    return isinstance(x,ast.Name) and x.id==name
def _attr(x,owner,name):
    return isinstance(x,ast.Attribute) and _root(x.value,owner)and x.attr==name
def _numeric(x):
    return isinstance(x,ast.Constant) and type(x.value)in (float,int)
def _windows(node):
    if not isinstance(node,ast.For) or not isinstance(node.target,ast.Tuple) or len(node.target.elts)!=2:return
    if not isinstance(node.iter,(ast.List,ast.Tuple)) or not 1<=len(node.iter.elts)<=96:return
    if not all(isinstance(a,(ast.Tuple,ast.List)) and len(a.elts)==2 and all(map(_numeric,a.elts)) and
               a.elts[0].value<a.elts[1].value for a in node.iter.elts):return
    if not all(isinstance(a,ast.Name)for a in node.target.elts):return
    lo,hi=(a.id for a in node.target.elts)
    hits=set()
    for x in ast.walk(node):
        if not isinstance(x,ast.Compare) or len(x.ops)!=1:continue
        if not isinstance(x.left,ast.Name) or x.left.id not in ('t','ts','time_s','times','time','clock','source_time_s'):continue
        y=x.comparators[0]
        if isinstance(y,ast.BinOp) and isinstance(y.op,(ast.Add,ast.Sub)) and _numeric(y.right):y=y.left
        if _root(y,lo) and isinstance(x.ops[0],(ast.Gt,ast.GtE)):hits.add((x.left.id,lo))
        if _root(y,hi) and isinstance(x.ops[0],(ast.Lt,ast.LtE)):hits.add((x.left.id,hi))
    return any((k,hi) in hits for k,v in hits if v==lo)

@lru_cache(maxsize=256)
def _inspect(script):
    # Limit only this optional static preview. Larger scripts retain normal mounting.
    if len(script)>65536:return {}
    try:tree=ast.parse(script)
    except (SyntaxError,ValueError,RecursionError,OverflowError):return {}
    nodes=list(ast.walk(tree));meta={}
    if sites:=marked(nodes):meta['scene_choices']=sites
    # An existing analysis can expose its operand order without lexically
    # sorting two object names from a different scene. Require an unambiguous
    # reference to the recorded object dictionary and one two-role unpacking.
    roots=set();targets=[]
    for n in nodes:
        if not isinstance(n,ast.Assign) or len(n.targets)!=1:continue
        dst=n.targets[0];v=n.value
        if isinstance(dst,ast.Name) and isinstance(v,ast.Subscript) and isinstance(v.value,ast.Subscript):
            if getattr(v.slice,'value',None)=='objects' and getattr(v.value.slice,'value',None)=='gt':roots.add(dst.id)
        if (isinstance(dst,(ast.Tuple,ast.List)) and len(dst.elts)==2 and all(isinstance(t,ast.Name) for t in dst.elts)
            and isinstance(v,ast.Call) and _root(v.func,'sorted') and len(v.args)==1 and isinstance(v.args[0],ast.Name)
            and not v.keywords):
            targets.append((v.args[0].id,[t.id for t in dst.elts],ast.get_source_segment(script,v)))
        # Recognize the same two GT roles after a previous adopter published
        # an explicit pair. Never turn an arbitrary pair of string literals
        # (such as hand sides or field names) into object selectors.
        if (isinstance(dst,(ast.Tuple,ast.List)) and len(dst.elts)==2 and all(isinstance(t,ast.Name) for t in dst.elts)
            and isinstance(v,ast.ListComp) and len(v.generators)==1 and _root(v.elt,'_gt_id')):
            c=v.generators[0]
            if (not c.is_async and _root(c.target,'_gt_id') and isinstance(c.iter,ast.List) and len(c.iter.elts)==2 and
                all(isinstance(z,ast.Constant) and isinstance(z.value,str) for z in c.iter.elts) and len(c.ifs)==1):
                test=c.ifs[0]
                if (isinstance(test,ast.Compare) and _root(test.left,'_gt_id') and len(test.ops)==1 and
                    isinstance(test.ops[0],ast.In) and isinstance(test.comparators[0],ast.Name)):
                    targets.append((test.comparators[0].id,[t.id for t in dst.elts],ast.get_source_segment(script,v)))
    valid=[(roles,source,key) for key,roles,source in targets if key in roots and key!='_gt_id' and
           len(set(roles))==2 and source and script.count(source)==1]
    if len(valid)==1:
        meta['object_pair']=valid[0][:2]
        meta['pair_source']=valid[0][2]
    wins=[n for n in nodes if _windows(n)]
    if len(wins)==1:
        source=ast.get_source_segment(script,wins[0].iter)
        if source and script.count(source)==1:meta['windows_s']=source
    # Binding hints are deliberately conservative: no trimming for directory
    # enumeration, indirect aliases, variadic argv, imports of local code or
    # other ways to inspect additional inputs.
    argv=[n for n in nodes if _attr(n,'sys','argv')]
    named=[n for n in nodes if isinstance(n,ast.Subscript) and _attr(n.value,'sys','argv') and
           isinstance(n.slice,ast.Constant) and type(n.slice.value)==int]
    if (argv and len(argv)==len(named) and not re.search(
        r'\b(?:listdir|walk|glob|rglob|iterdir|getattr|globals|locals|exec|eval|argparse|environ|import_module|__import__|vars|inspect|subprocess|runpy|os)\b|from\s+sys\s+import|sys\s+as\s+\w+|\bargv\s*=',script)):
        meta['fixed_args']=tuple(sorted({n.slice.value for n in named}))
    if any(isinstance(x,ast.Constant) and type(x.value)==float for x in nodes):
        for n in nodes:
            if not isinstance(n,ast.Compare):continue
            if any(isinstance(x,ast.Name) and x.id in ('t','time','ts','time_s','clock','source_time_s','times')for x in ast.walk(n))and any(_numeric(x)for x in ast.walk(n)):
                meta['time_constant']=True
    # Surface exact event queries in an existing seconds array. No inference from
    # a frame number, a step count or a command channel, and no implicit retiming.
    if 'argmin' in script:
        hits=_sample_literals(script,nodes)
        if hits:meta['sample_slots']=hits
    # Flag literal body/geom/channel selectors even when the original script
    # assigns a constant to a variable or indexes in a loop.
    for n in nodes:
        if not isinstance(n,ast.Subscript) or not isinstance(n.value,ast.Attribute):continue
        name=n.value.attr
        if name in ('xpos','xmat','xquat','geom_bodyid','geom_xpos','geom_xmat','geom_pos','geom_size','geom_quat','geom_friction','body_mass','body_pos','body_inertia','jnt_bodyid'):
            if _numeric(n.slice) or isinstance(n.slice,ast.Name):meta['check_geometry']=True
        elif name in ('qpos','qvel','ctrl','actuator_force','jnt_qposadr')and any(_numeric(x)for x in ast.walk(n.slice)):
            meta['check_channels']=True
    return meta

def _sample_literals(script,nodes):
    np_names={a.asname or 'numpy' for n in nodes if isinstance(n,ast.Import) for a in n.names if a.name=='numpy'}
    clocks=set()
    stores={}
    for n in nodes:
        if isinstance(n,ast.Name)and isinstance(n.ctx,ast.Store):stores[n.id]=stores.get(n.id,0)+1
        if (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
            and isinstance(n.value,ast.Subscript) and getattr(n.value.slice,'value',None)=='time_s'):
            clocks.add(n.targets[0].id)
    clocks={x for x in clocks if stores[x]==1}
    def numpy_op(x,key):
        return isinstance(x,ast.Attribute) and x.attr==key and isinstance(x.value,ast.Name) and x.value.id in np_names
    points=[]
    for x in nodes:
        if not (isinstance(x,ast.Call)and numpy_op(x.func,'argmin')and len(x.args)==1 and not x.keywords):continue
        v=x.args[0]
        if not (isinstance(v,ast.Call) and len(v.args)==1 and not v.keywords and
                (_root(v.func,'abs') or numpy_op(v.func,'abs'))):continue
        b=v.args[0]
        if not (isinstance(b,ast.BinOp) and isinstance(b.op,ast.Sub) and isinstance(b.left,ast.Name)
                and b.left.id in clocks and _numeric(b.right) and b.left.lineno==b.right.lineno==x.lineno==x.end_lineno):continue
        line=script.split('\n')[x.lineno-1].encode()
        token=line[x.col_offset:x.end_col_offset].decode()
        if script.count(token)!=1 or len(token)>160 or not (0<=b.right.value<1e12):return ()
        points.append((x.lineno,x.col_offset,token,b.right.col_offset-x.col_offset,b.right.end_col_offset-x.col_offset,b.right.value))
    # Ambiguous or long tables remain editable Python. Do not collapse old instants.
    if not points or len(points)>8 or len({p[-1] for p in points})!=len(points):return ()
    return tuple(p[2:] for p in sorted(points))

def adjust_samples(files,meta,selections):
    """Edit only the selected time literals, leaving units, index logic and all other code in the original script."""
    import math
    slots=meta.get('sample_slots')
    if (not slots or not isinstance(selections,list) or len(selections)!=len(slots)
        or not all(type(v)in(int,float) and 0<=v<1e12 and math.isfinite(v) for v in selections)):
        raise ValueError('Specify one source time in seconds per displayed nearest-sample query, or use an exact source edit.')
    name=meta['entry'];body=files[name];patches=[]
    for v,(expr,first,last,old) in zip(selections,slots):
        token=expr.encode()
        if body.count(token)!=1:raise ValueError('A nearest-sample expression has changed.')
        start=body.index(token)
        patches.append((start+first,start+last,str(v).encode()))
    for first,last,rep in reversed(sorted(patches)):body=body[:first]+rep+body[last:]
    files[name]=body

def inspect(spec):
    args=spec['argv']
    entry=next((x[6:]for x in args[1:]if x.startswith('/code/')and x.endswith('.py')and x[6:]in spec['files']),None)
    if not entry:return {}
    start=args.index('/code/'+entry)
    script=spec['files'][entry].decode(errors='replace')
    meta=dict(_inspect(script),entry=entry,start=start)
    options={}
    for i,s in enumerate(args[start+1:],start+1):
        if len(s)>16384 or not s.lstrip().startswith('{'):continue
        try:v=json.loads(s)
        except (TypeError,ValueError,RecursionError):continue
        if not isinstance(v,dict)or not v or any(not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,47}',k)for k in v):continue
        if any(s in str(v)for s in ('/inputs/','/result/','/code/')):continue
        options[i]=v
    if len(options)==1:
        i,v=next(iter(options.items()))
        # Versioned transfer contracts can declare neutral defaults for an
        # actual historical command. Never leak its source window by default.
        defaults=spec['receipt'].get('adapt_defaults')
        if defaults is not None:
            if not isinstance(defaults,dict)or not set(v)<=set(defaults):raise ValueError('Mismatched adapter defaults.')
            v=defaults
        meta['options']=(i,v)
    return meta

def arguments(spec,request,transfer):
    meta=inspect(spec)
    args=list(spec['argv'])
    if spec['receipt'].get('adapt_defaults')is not None:
        index,defaults=meta['options']
        args[index]=json.dumps(defaults,separators=(',',':'),allow_nan=False)
    if request.get('parameters')is not None:
        if 'options' not in meta:raise ValueError('This job has no single parameter dictionary. Use its editable arguments or source.')
        index,old=meta['options']
        if str(index)in {str(k)for k in request.get('argv_updates',{})}:raise ValueError('Select the named parameters or an argv update for this argument.')
        new=request['parameters']
        if not isinstance(new,dict) or not set(new)<=set(old):raise ValueError('Change only the listed semantic parameters.')
        args[index]=json.dumps({**old,**new},separators=(',',':'),allow_nan=False,ensure_ascii=False)
    if transfer and 'fixed_args'in meta and len(spec['files'])==1 and not spec['request'].get('control_output'):
        last=meta['start']+max(meta['fixed_args'],default=0)
        if 0<last<len(args)-1 and all(x.startswith('/inputs/')for x in args[last+1:]):
            args=args[:last+1]
    return args,meta

def adjust_windows(files,meta,windows):
    import math
    if 'windows_s'not in meta:raise ValueError('This method has no unambiguous time-window parameter. Use request.edits for a custom edit.')
    if (not isinstance(windows,list) or not windows or
        not all(isinstance(pair,(list,tuple))and len(pair)==2 and
                all(type(v)in (int,float) and math.isfinite(v) for v in pair)and pair[0]<pair[1]for pair in windows)):
        raise ValueError('Give ordered [start_s,end_s] pairs on the current source clock.')
    name=meta['entry'];old=meta['windows_s'].encode()
    if files[name].count(old)!=1:raise ValueError('The tested window definition changed.')
    files[name]=files[name].replace(old,json.dumps(windows,allow_nan=False).encode())


def adjust_pair(files,meta,pair):
    if not meta.get('object_pair'):raise ValueError('No unambiguous two-object roles were found. Use an exact source edit.')
    if not isinstance(pair,(tuple,list)) or len(pair)!=2 or not all(
            isinstance(o,str) and o.strip() and len(o)<256 and not any(c in o for c in '\n\r\0')for o in pair) or pair[0]==pair[1]:
        raise ValueError('Give two distinct current GT object IDs in the order printed on the method card.')
    key=meta['entry'];before=meta['object_pair'][1].encode()
    if files[key].count(before)!=1:raise ValueError('The retained pair expression has changed.')
    expressed='[_gt_id for _gt_id in '+json.dumps(list(pair),ensure_ascii=True)+' if _gt_id in '+meta['pair_source']+']'
    files[key]=files[key].replace(before,expressed.encode())



# Older releases sometimes wrote e.g. "O02@0015@0001"+suffix in hand-built scripts.
# Detect complete names from literal loops only. Expansion is used solely for explicit
# adaptation by object ID, never to alter a replay or to infer current physical roles.
ROLE_FRAGMENT=re.compile(r'(?<![A-Za-z0-9])O[0-9]{2}@[0-9]{4}@[0-9]{1,4}(?![A-Za-z0-9@])')
def assembled_roles(files):
    fragments=set();complete=set();expanded=dict(files)
    for filename,source in files.items():
        if not filename.endswith('.py') or b'@'not in source or len(source)>65536:continue
        text=source.decode('utf-8','replace')
        if not ROLE_FRAGMENT.search(text):continue
        try:tree=ast.parse(text)
        except (ValueError,SyntaxError,OverflowError,RecursionError):continue
        parents={child:node for node in ast.walk(tree)for child in ast.iter_child_nodes(node)}
        # Use byte offsets even for non-ASCII source comments or literal strings.
        starts=[0]
        for line in source.splitlines(keepends=True):starts.append(starts[-1]+len(line))
        swaps=[]
        for node in ast.walk(tree):
            if not (isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add)
                and isinstance(node.left,ast.Constant)and isinstance(node.left.value,str)):continue
            val=node.left.value
            match=ROLE_FRAGMENT.search(val)
            if not match or match.end()!=len(val):continue
            right=node.right
            stringify=isinstance(right,ast.Call) and _root(right.func,'str') and len(right.args)==1 and not right.keywords
            var=right.args[0]if stringify else right
            if not isinstance(var,ast.Name):continue
            cur=parents.get(node)
            while cur is not None and not isinstance(cur,(ast.ListComp,ast.GeneratorExp,ast.SetComp,ast.DictComp,
                                                           ast.For,ast.Lambda,ast.FunctionDef,ast.AsyncFunctionDef)):
                cur=parents.get(cur)
            if isinstance(cur,ast.For):loop=cur
            elif getattr(cur,'generators',None) and len(cur.generators)==1:loop=cur.generators[0]
            else:continue
            if not _root(loop.target,var.id):continue
            if any(isinstance(n,ast.Name)and n.id==var.id and not isinstance(n.ctx,ast.Load)
                   and n is not loop.target for n in ast.walk(cur)):continue
            it=loop.iter
            if isinstance(it,ast.Constant)and isinstance(it.value,str):items=list(it.value)
            elif isinstance(it,(ast.List,ast.Tuple)) and all(isinstance(n,ast.Constant)and (type(n.value)is str
                        or (stringify and type(n.value)is int))for n in it.elts):items=[str(n.value)for n in it.elts]
            else:continue
            if not (1<=len(items)<=32 and all(re.fullmatch(r'O[0-9]{2}@[0-9]{4}@[0-9]{5}',match[0]+s) for s in items)):continue
            suffix=ast.get_source_segment(text,right)
            if suffix is None:continue
            mapping={v:val+v for v in items}
            replacement=(repr(mapping)+'['+suffix+']').encode()
            swaps.append((starts[node.lineno-1]+node.col_offset,starts[node.end_lineno-1]+node.end_col_offset,replacement))
            fragments.add(match[0]);complete.update(match[0]+v for v in items)
        for a,b,new in sorted(swaps,reverse=True):source=source[:a]+new+source[b:]
        if swaps:expanded[filename]=source
    return fragments,complete,expanded

"""Optional static edit hints for literal scene choices in the user's original code."""
def marked(nodes):
    # Discover *where* a physical choice is made. Never substitute model numbers,
    # infer an object from the sort order, or convert indices to seconds.
    import ast,re
    bind={}; fixed={}; ordinal=set(); selector=set()
    for node in nodes:
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            v=node.value
            if re.fullmatch(r'(?:mechanism_[0-9]+_(?:O[0-9]+@[0-9]+@[0-9]+)?|object_[0-9]+)',v):
                selector.add(node.lineno)
        elif isinstance(node,ast.Assign):
            if len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
            v=node.value
            if isinstance(v,ast.Call) and getattr(v.func,'id',None)in ('sorted','list','tuple') and v.args:v=v.args[0]
            if isinstance(v,(ast.ListComp,ast.GeneratorExp,ast.SetComp)):
                if any(isinstance(n,ast.Subscript)and getattr(n.slice,'value',None)=='object_id'for n in ast.walk(v.elt)):
                    bind[node.targets[0].id]=node.lineno
            elif isinstance(v,ast.Call)and getattr(v.func,'attr',None)=='keys':v=v.func.value
            if isinstance(v,ast.Subscript)and getattr(v.slice,'value',None)=='objects':bind[node.targets[0].id]=node.lineno
        elif isinstance(node,ast.For) and isinstance(node.target,ast.Name) and isinstance(node.iter,(ast.List,ast.Tuple)):
            if node.iter.elts and all(isinstance(z,ast.Constant)and type(z.value)in (int,float) for z in node.iter.elts):
                fixed[node.target.id]=node
    clocks=set()
    for node in nodes:
        if isinstance(node,ast.Subscript)and isinstance(node.value,ast.Name)and node.value.id in bind:
            arg=node.slice
            if isinstance(arg,ast.UnaryOp) and isinstance(arg.op,ast.USub):arg=arg.operand
            if isinstance(arg,ast.Constant)and type(arg.value)is int:ordinal.update((bind[node.value.id],node.lineno))
        if fixed and isinstance(node,ast.Call)and getattr(node.func,'attr','')=='argmin':
            for n in ast.walk(node):
                if not isinstance(n,ast.Name) or n.id not in fixed:continue
                init=fixed[n.id]
                if init.lineno<=node.lineno<=init.end_lineno:clocks.add(init.lineno)
    return {key:sorted(rows)[:4]for key,rows in (('object order',ordinal),('named model bodies',selector),('literal sampling list',clocks)) if rows}


def scene_choices(spec):
    """Summarize exact edit sites, without touching archived parameters."""
    if (spec.get('receipt')or{}).get('authority')=='engineering_qualification':return {}
    found={}
    for name,raw in spec.get('files',{}).items():
        if not name.endswith('.py') or not any(tag in raw for tag in (b'object',b'mechanism_',b'argmin')):continue
        note=_inspect(raw.decode(errors='replace')).get('scene_choices')
        if note:found[name]=note
    return found


# A job can retain the whole immutable example for editing and still run a
# single use of one module. This is an input selector, never proof of a call.
def python_closure(argv,files,optional):
    """Static, flat /code imports only. Preserve complete bundles for indirect access."""
    # A file preview can use exactly the addressed source without executing it.
    if (len(argv)==4 and argv[0]in ('head','tail') and argv[1]=='-n' and argv[2].isdecimal()
            and argv[3].startswith('/code/') and argv[3][6:]in optional
            and all(re.fullmatch('[A-Za-z_][A-Za-z0-9_]*[.]py',s)for s in files)):
        return {argv[3][6:]}
    if argv and argv[0] in ('env','/usr/bin/env'):
        from .case_workbench import _python_position
        pos=_python_position(argv)
        if not pos or not all(re.fullmatch(r'(?:OPENBLAS|OMP|MKL|NUMEXPR)_NUM_THREADS=[0-9]+',s) for s in argv[1:pos]):return
        argv=argv[pos:]
    if argv and argv[1:2]==['-u']:argv=[argv[0],*argv[2:]]
    if (not optional or not argv or argv[0] not in ('python','python3') or len(argv)<2 or
            not optional<=files.keys() or len(files)>48 or
            any(not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*[.]py',s) for s in files) or
            any(s in files for s in ('sitecustomize.py','usercustomize.py','__init__.py','__main__.py'))):
        return
    if argv[1]=='-c' and len(argv)>2:
        root='<inline>';tail=argv[3:];data=argv[2].encode()
        files={**files,root:data}
    elif argv[1].startswith('/code/') and argv[1][6:] in files:
        root=argv[1][6:];tail=argv[2:]
    else:return
    if any('/code' in v or '.py' in v for v in tail):return
    # Limit analysis of role-written text. Unknown layouts, dynamic imports,
    # other code readers and subprocesses keep their previous mount semantics.
    known={'contextlib','threadpoolctl','numpy','math','scipy','mujoco','sys','json','collections','functools','itertools','time',
           'dataclasses','typing','PIL','hashlib','re','textwrap','pathlib','statistics','bisect',
           'warnings','copy','enum','operator','numbers','random','decimal','heapq','agent_retarget'}
    dynamic={'__import__','__file__','__loader__','__spec__','__builtins__','__cached__','__dict__',
             '__globals__','__getattribute__','__class__','__subclasses__','__code__','__getattr__','globals','locals','vars','getattr','setattr','eval','exec','compile','execfile','find_spec',
             'glob','rglob','iterdir','walk','listdir','import_module','readlink','run_path','run_module',
             'chdir','scandir','popen','modules','argv0','executable','meta_path','path_hooks','load_module'}
    pending=[root];seen=set()
    while pending:
        key=pending.pop()
        if key in seen:continue
        source=files[key]
        if len(source)>128*1024:return
        if b'coding'in b'\n'.join(source.split(b'\n',2)[:2]):return
        try:tree=ast.parse(source.decode('utf-8'))
        except (SyntaxError,ValueError,RecursionError,UnicodeError,LookupError,TypeError):return
        seen.add(key)
        # A common inline program inserts the already-mounted directory explicitly.
        path_literals=set()
        for call in tree.body:
            if isinstance(call,ast.Expr) and isinstance((c:=call.value),ast.Call) and isinstance(c.func,ast.Attribute) and _attr(c.func.value,'sys','path'):
                if ((c.func.attr=='append' and len(c.args)==1) or
                     (c.func.attr=='insert' and len(c.args)==2 and isinstance(c.args[0],ast.Constant) and c.args[0].value==0)):
                    if isinstance(c.args[-1],ast.Constant) and c.args[-1].value=='/code':
                        path_literals.update((c.func.value,c.args[-1]))
        path_literals.update(n.value for n in ast.walk(tree)if isinstance(n,ast.Subscript)
                             and _attr(n.value,'sys','argv') and isinstance(n.slice,ast.Constant)
                             and type(n.slice.value)is int and n.slice.value>0)
        for node in ast.walk(tree):
            if node in path_literals:continue
            if isinstance(node,ast.Attribute)and _attr(node,'sys','argv'):return
            if isinstance(node,ast.Constant) and isinstance(node.value,(str,bytes)):
                value=node.value if isinstance(node.value,str)else str(node.value)
                if '/code' in value or '.py' in value or value in ('code','__import__'):return
            if isinstance(node,ast.Name) and node.id in dynamic:return
            if isinstance(node,ast.Attribute) and (node.attr in dynamic or _attr(node,'sys','path')):return
            if isinstance(node,ast.Subscript) and _attr(node.value,'sys','argv') and (
                not isinstance(node.slice,ast.Constant) or type(node.slice.value)is not int or node.slice.value<1):return
            if isinstance(node,ast.ImportFrom):
                if node.level or not node.module or any(n.name in dynamic or (node.module=='sys' and n.name in ('path','argv','*')) for n in node.names):return
                modules=(node.module,)
            elif isinstance(node,ast.Import):modules=[m.name for m in node.names]
            else:continue
            for module in modules:
                name=module.partition('.')[0]
                if name+'.py' in files:
                    if name!=module or name in known:return
                    pending.append(name+'.py')
                elif name not in known:return
    # The caller may explicitly supply a script as data; only implicit extra
    # files of a bundle actually selected by import can be omitted.
    seen.discard('<inline>')
    return seen

def entry_sources(spec):
    """Scope advertised computations to the selected command and its plain imports.
    Never mutate the archive or constrain a deliberate edit or dynamic loader.
    """
    files=spec['files']
    if len(files)<2 or len(files)>48 or sum(map(len,files.values()))>262144:return files
    argv=spec.get('argv') or ()
    if not argv or argv[0] in ('head','tail'):return files
    selected=python_closure(argv,files,set(files))
    if not selected or len(selected)==len(files):return files
    return {n:src for n,src in files.items() if n in selected}
