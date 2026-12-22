"""Small JSON/RPC program worker; no model client or numerical backend loaded.

Restricted Python and process/resource separation are not an OS sandbox. The
host deliberately does not offer arbitrary files, imports, evaluator objects,
or Python providers to generated code. Numerical work stays in explicit tools.
"""
import ast
import builtins
import json
import math
import resource
import sys


BUILTINS = ('abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'isinstance', 'iter', 'len',
            'list', 'max', 'min', 'next', 'range', 'repr', 'reversed', 'round', 'set', 'sorted',
            'str', 'sum', 'tuple', 'zip', 'Exception', 'ValueError', 'TypeError')
TOOL_DISPATCH = 'call_tool'
METHODS = {'append', 'extend', 'insert', 'get', 'items', 'keys', 'values', 'copy', 'pop', 'sort',
           'index', 'count', 'update', 'setdefault', 'add', 'discard', 'issubset', 'join',
           'find', 'isdigit', 'lower', 'replace', 'split', 'rsplit', 'splitlines', 'startswith', 'endswith', 'strip', 'rstrip', 'zfill'}
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal,
             ast.AsyncFunctionDef, ast.Await, ast.With, ast.AsyncWith)


def validate_program(source, tool_names):
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 64000:
        raise ValueError('Expected a nonempty Python program up to 64000 bytes')
    tree = ast.parse(source, filename='<rua-program>', mode='exec')
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    names = {node.name for node in functions}
    if 'run' not in names:
        raise ValueError('Define run(context) returning a JSON object')
    if names & (set(tool_names) | set(BUILTINS) | {'math', TOOL_DISPATCH}):
        raise ValueError('Program functions cannot replace registered tools or builtins')
    permitted = names | set(tool_names) | set(BUILTINS) | {TOOL_DISPATCH}
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    bound.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    dispatches = []
    # Permit only the documented, single-argument text decoder. No
    # module, files, callbacks or new RPC capabilities enter the program.
    decoders = {c.func: c for c in ast.walk(tree) if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute) and c.func.attr == 'loads'
                and isinstance(c.func.value, ast.Name) and c.func.value.id == 'json'}
    for call in decoders.values():
        if len(call.args) != 1 or call.keywords or isinstance(call.args[0], ast.Starred):
            raise ValueError('Use json.loads(text) on one complete JSON value')
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError(f'{type(node).__name__} is not available; use registered tools')
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise ValueError('Decorators are not available')
            if node.name.startswith('_'):
                raise ValueError('Private function names are not available')
        if isinstance(node, ast.Name) and node.id.startswith('_') and node.id != '_':
            raise ValueError('Private names are not available')
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id == TOOL_DISPATCH:
            raise ValueError('The registered tool dispatcher cannot be reassigned.')
        if isinstance(node, ast.arg) and (node.arg.startswith('_') or node.arg == TOOL_DISPATCH):
            raise ValueError('Private and tool-dispatch argument names are not available.')
        if isinstance(node, ast.Attribute):
            if node in decoders:
                continue
            is_math = isinstance(node.value, ast.Name) and node.value.id == 'math'
            if node.attr.startswith('_') or (not is_math and node.attr not in METHODS):
                raise ValueError('Only public math operations and JSON collection methods are available. '
                                 f'Unsupported attribute: {node.attr}. Call registered tools by their own names.')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in permitted:
                if node.func.id not in bound:
                    raise ValueError(f'Unregistered function: {node.func.id}')
                dispatches.append(node)
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError('Call named functions, documented collection methods or call_tool(name, ...)')
    # A program may pass around a registered tool. Route indirect calls through
    # the same worker proxies and host argument/call-budget checks.
    for node in dispatches:
        node.args.insert(0, node.func)
        node.func = ast.copy_location(ast.Name(id='_call_tool', ctx=ast.Load()), node)
    for attr, call in decoders.items():
        call.func = ast.copy_location(ast.Name(id='_read_json_text', ctx=ast.Load()), attr)
    return tree


def _read_json_text(value, /):
    if not isinstance(value, str):
        raise ValueError('json.loads expects JSON text')
    def numeric(text):
        number = float(text)
        if not math.isfinite(number):
            raise ValueError('Non-finite JSON numbers are unavailable')
        return number
    return json.loads(value, parse_float=numeric, parse_constant=numeric)


def send(value):
    encoded = json.dumps(value, allow_nan=False)
    if len(encoded.encode()) > 4*1024*1024:
        raise ValueError('Program result exceeds the JSON boundary; use artifact handles')
    sys.stdout.write(encoded + '\n')
    sys.stdout.flush()


def worker():
    request = json.loads(sys.stdin.readline())
    limits = request['limits']
    resource.setrlimit(resource.RLIMIT_CPU, (limits['cpu_s'], limits['cpu_s']))
    resource.setrlimit(resource.RLIMIT_AS, (limits['memory_bytes'], limits['memory_bytes']))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    safe = {name: getattr(builtins, name) for name in BUILTINS}
    environment = {'__builtins__': safe, 'math': math, '_read_json_text': _read_json_text}

    def proxy(name):
        def invoke(*args, **kwargs):
            send(dict(kind='tool', name=name, args=args, kwargs=kwargs))
            reply = json.loads(sys.stdin.readline())
            if not reply['ok']:
                raise ValueError(reply['error'])
            return reply['value']
        return invoke

    proxies = {name: proxy(name) for name in request['tool_names']}
    proxy_ids = {id(tool) for tool in proxies.values()}

    def call_tool(target, /, *args, **kwargs):
        if type(target) is str:
            target = proxies.get(target)
        if id(target) not in proxy_ids:
            raise ValueError('Choose a registered tool by its public name or function.')
        return target(*args, **kwargs)

    environment.update(proxies)
    environment[TOOL_DISPATCH] = environment['_call_tool'] = call_tool
    try:
        tree = validate_program(request['source'], request['tool_names'])
        exec(compile(tree, '<rua-program>', 'exec'), environment, environment)
        result = environment['run'](request['context'])
        if not isinstance(result, dict):
            raise ValueError('run(context) must return a JSON object')
        send(dict(kind='result', ok=True, value=result))
    except Exception as exc:
        send(dict(kind='result', ok=False, error=f'{type(exc).__name__}: {exc}'))


if __name__ == '__main__':
    worker()
