"""On-demand perception inside RUA1, with immutable estimate handles.

The agent chooses evidence and tool order. Existing isolated frontends perform
full inference; their paths, weights and resource settings stay host-owned.
This is a tool workspace, not a new mandatory stage or a physical certificate.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import time
import re

from agent_retarget.rgbd import observations
from agent_retarget.rgbd.rgbd_contract import relative_file, load_manifest
from agent_retarget.common import dump, verified_digest as digest, _file_identity
from .program import Tool, ToolFeedbackError, InfrastructureToolError, record_dispatch, record_tool_time
from .observe import obj

# Executed inside the configured interpreter, before importing the provider.
# A wrapper or unrelated installed package cannot substitute another checkout.
_PROVIDER_BOOTSTRAP = r"""import sys,os,json,hashlib,importlib.util,runpy
from pathlib import Path
root=Path(sys.argv[1]).resolve(); module=sys.argv[2]; expected=json.loads(sys.argv[3]); receipt=Path(sys.argv[4]); args=sys.argv[5:]
sys.path.insert(0,str(root))
for name,item in expected.items():
    p=Path(item['path']).resolve()
    if not p.is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:
        raise RuntimeError('Frozen provider source identity changed')
    spec=importlib.util.find_spec(name)
    if spec is None or spec.origin is None or Path(spec.origin).resolve()!=p:
        raise RuntimeError('Provider import origin differs from frozen source')
    loaded=sys.modules.get(name)
    if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=p:
        raise RuntimeError('Already-loaded provider package differs from frozen source')
receipt.write_text(json.dumps({'schema':'dex-provider-origin-v1','source_root':str(root),'module':module,'verified_modules':expected}))
if module=='agent_retarget.rua.adaptive_contact_views' and args[:1]==['--private-owner-receipt']:
    # Private IPC only. Imported render(), diagnostics and independent observers keep their original format.
    from agent_retarget import common
    from agent_retarget.rua.camera_lifetime import _pack_contact_views
    common._private_contact_encoder = _pack_contact_views
    args=args[1:]
sys.argv=[module,*args]
runpy.run_module(module,run_name='__main__',alter_sys=True)
"""


def provider_files(provider, config):
    """Files actually read by the existing providers; host configuration only."""
    if provider == 'sam':
        if config.get('version')!='sam3.1':raise ValueError('New RUA1 requires official SAM3.1; legacy fallback is disabled')
        source=Path(config['source']).resolve()
        files=[*source.rglob('*.py'),Path(config['checkpoint']).resolve(),Path(config['bpe']).resolve()]
        if not (source/'sam3').is_dir() or not all(p.is_file() for p in files):raise ValueError('Incomplete official SAM3.1 provider')
        return sorted({p.resolve() for p in files})
    source=Path(config['source']).resolve()
    files=list(source.rglob('*.py'))
    if not files:raise ValueError('Existing provider source checkout is required')
    if provider == 'da3':
        files += [Path(config['checkpoint']),Path(config['checkpoint']).parent/'config.json']
    elif provider == 'moge':
        dependencies=list(Path(config['dependencies']).rglob('*.py'))
        if not dependencies:raise ValueError('Bind the actual utils3d dependency used by MoGe')
        files += [Path(config['checkpoint'])]+dependencies
    elif provider == 'geocalib':
        files += [Path(config['weights'])]+list(Path(config['dependencies']).rglob('*.py'))
    elif provider == 'sam3d':
        settings=Path(config['config']).resolve()
        if not settings.is_file() or not (source/'sam3d_objects').is_dir():
            raise ValueError('Bind the installed SAM3D source and local checkpoint configuration')
        files += sorted(p for p in settings.parent.iterdir()
                        if p.is_file() and p.suffix in ('.yaml','.ckpt','.pt','.safetensors'))
    elif provider == 'wilor':
        files += [Path(config['weights'])/n for n in ('model_config.yaml','wilor_final.ckpt','detector.pt')]
        files += [p for p in (source/'mano_data').rglob('*') if p.is_file()]
    else:
        files += [p for p in (source/'weights').glob('*/*') if p.is_file()]
    if not all(p.is_file() for p in files):raise ValueError('Existing provider weights/configuration incomplete')
    return sorted({p.resolve() for p in files})


def bind_provider(provider, **config):
    """Bind an installed frontend without downloading/upgrading dependencies."""
    return dict(config,input_sha256={str(p):digest(p) for p in provider_files(provider,config)})


def geocalib_readiness(config, timeout=20):
    """Test imports in the configured CPU interpreter, before a provider call is reserved."""
    check = ('import sys; sys.path[:0] = sys.argv[1:]; '
             'import torch, cv2; from PIL import Image; from geocalib import GeoCalib')
    environment = {key: value for key, value in os.environ.items()
                   if key in ('PATH', 'LD_LIBRARY_PATH', 'LANG', 'LC_ALL', 'TMPDIR')}
    environment.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    try:
        result = subprocess.run([config['python'], '-B', '-c', check, config['source'], config['dependencies']],
                                env=environment, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(available=False, timed_out=True, reason='GeoCalib interpreter preflight timed out')
    except OSError:
        return dict(available=False, timed_out=False, reason='GeoCalib interpreter could not start')
    if result.returncode == 0:
        return dict(available=True)
    missing = re.search(r"ModuleNotFoundError: No module named '([a-zA-Z0-9_.]+)'", result.stderr)
    return dict(available=False, reason='GeoCalib dependency is missing: '+missing[1] if missing
                else 'GeoCalib failed to import in its configured interpreter')


def provider_failure_feedback(folder):
    generic = 'Provider failed; its attempted call and host log are retained'
    with (folder/'provider.log').open('rb') as stream:
        stream.seek(max(0, stream.seek(0, 2) - 2048))
        lines = stream.read().splitlines()
    if lines and lines[-1] == b'RuntimeError: TetGen runtime error code 3':
        return ('TetGen reported code 3 during constrained tetrahedralization. '
                'Inspect the submitted mesh for intersecting or degenerate facets. '
                'Use source-supported geometry for a revised solid, or record the missing '
                'geometry evidence with the object ID if the available mesh is insufficient.')
    if lines and lines[-1] == (b'ValueError: Solid collision provider requires a closed consistently '
                              b'wound source; repair missing geometry explicitly, never substitute surface skins'):
        return ('Solid collision generation requires a closed, consistently wound mesh. '
                'Inspect the registered candidate topology and select or request a source-supported '
                'solid before repeating scene construction.')
    return generic


def provider_module_identity(module):
    root=Path(__file__).resolve().parents[2]
    parts=module.split('.')
    if len(parts)<2 or parts[0]!='agent_retarget' or any(not part.isidentifier() for part in parts):
        raise ValueError('Provider must be a frozen agent_retarget module')
    identity={}
    for i in range(1,len(parts)+1):
        name='.'.join(parts[:i]);target=root.joinpath(*parts[:i])
        target=(target/'__init__.py') if i<len(parts) else target.with_suffix('.py')
        target=target.resolve()
        if not target.is_relative_to(root) or not target.is_file():raise ValueError('Frozen provider module is unavailable')
        identity[name]=dict(path=str(target),sha256=digest(target))
    return root, identity


def verify_provider_origin(folder, module, *, identity=None):
    root = Path(__file__).resolve().parents[2]
    if identity is None:
        root, identity = provider_module_identity(module)
    receipt = Path(folder)/'PROVIDER_ORIGIN.json'
    expected_receipt=dict(schema='dex-provider-origin-v1',source_root=str(root),module=module,verified_modules=identity)
    if not receipt.is_file() or json.loads(receipt.read_text())!=expected_receipt:
        raise ValueError('Provider did not verify its actual frozen module origin')
    for entry in identity.values():
        if digest(entry['path'])!=entry['sha256']:raise ValueError('Frozen provider source changed during execution')


def run_provider(provider,config,folder,module,arguments,bindings,*,timeout_s=None,gpu_wait_timeout_s=None):
    """Shared host-only provider execution, including scene completion tools.

    Generated programs receive neither environment paths nor this callable;
    their registered tools resolve inputs and choose the fixed module/config.
    """
    folder=Path(folder)
    prepared = time.monotonic()
    for path,signature in bindings.items():
        if digest(path)!=signature:raise ValueError('Frozen input/provider changed')
    needs_gpu=provider in ('foundationpose','sam','sam3d') or config.get('device')=='cuda:0'
    if needs_gpu and not os.environ.get('DEX_RGBD_GPU_LEASE'):
        if not os.environ.get('DEX_STAGE_GPU_WORK'):
            raise InfrastructureToolError('Host GPU leasing is not configured; suspend this stage before another model request')
        from agent_retarget.rgbd.stage_gpu import GpuAdmissionDeferred, stage_gpu
        record_tool_time('input_preparation', time.monotonic()-prepared)
        waiting = time.monotonic()
        label='perception/'+provider
        if provider=='sam':
            from agent_retarget.rgbd.sam_resource_profile import qualified_seed
            if qualified_seed(config,module,arguments,bindings):
                label='perception/sam_single_image'
        try:
            with stage_gpu(folder/'RESOURCE.json', label, wait_timeout_s=gpu_wait_timeout_s):
                record_tool_time('queue_wait', time.monotonic()-waiting)
                return run_provider(provider,config,folder,module,arguments,bindings,timeout_s=timeout_s)
        except GpuAdmissionDeferred as deferred:
            record_tool_time('queue_wait', deferred.wait_s)
            raise
    root, identity = provider_module_identity(module)
    receipt=(folder/'PROVIDER_ORIGIN.json').resolve()
    command=[config['python'],'-c',_PROVIDER_BOOTSTRAP,str(root),module,json.dumps(identity),str(receipt),*map(str,arguments)]
    environment=dict(os.environ,PYTHONPATH=str(root),
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',YOLO_AUTOINSTALL='False')
    if needs_gpu and (config.get('cuda_use_pci_index') or os.environ.get('DEX_RGBD_CUDA_PCI_INDEX')=='1'):
        index=os.environ.get('MUJOCO_EGL_DEVICE_ID','')
        if not index.isdigit() or not os.environ.get('DEX_RGBD_GPU_LEASE'):
            raise InfrastructureToolError('This host requires the PCI index of the leased GPU')
        environment.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index)
    if (os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1' and needs_gpu
            and not provider.startswith('reference_') and provider!='adaptive_contact_views'):
        from agent_retarget.rgbd.stage_gpu import pin_visible_device

        cuda_binding=pin_visible_device(config['python'],environment)
        dump(folder/'CUDA_DEVICE.json',cuda_binding)
    if module=='agent_retarget.scene_init.context_tools':environment['MUJOCO_GL']='disable'
    if provider=='adaptive_contact_views' and config.get('software_egl') is True:
        environment.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                           EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1', LP_NUM_THREADS='2')
        for key in ('MUJOCO_EGL_DEVICE_ID', 'DEX_RUA_RENDER_EGL_DEVICE_ID'):
            environment.pop(key, None)
    for key in list(environment):
        if key.startswith('ASTRA_') or key in ('OPENAI_API_KEY','ANTHROPIC_API_KEY'):environment.pop(key)
    request_path = folder/'REQUEST.json'
    request = json.loads(request_path.read_text()) if request_path.is_file() else {}
    record_tool_time('input_preparation', time.monotonic()-prepared)
    started=time.monotonic();timed_out=False
    with (folder/'provider.log').open('x') as stream:
        process=subprocess.Popen(command,env=environment,stdout=stream,stderr=subprocess.STDOUT)
        record_dispatch(provider, request.get('dispatch_key') or request.get('seed_signature'))
        dump(folder/'EXECUTION.json',dict(pid=process.pid,command=command,state='running'))
        try:code=process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out=True;process.kill();code=process.wait()
    finished = time.monotonic()
    record_tool_time('provider_execution', finished-started)
    result=dict(pid=process.pid,command=command,state='complete' if code==0 else 'provider_error',
        returncode=code,wall_s=finished-started,full_provider=True,timed_out=timed_out)
    dump(folder/'EXECUTION.json',result)
    if code:raise ToolFeedbackError(provider_failure_feedback(folder))
    verify_provider_origin(folder, module, identity=identity)
    for path,signature in bindings.items():
        if digest(path)!=signature:raise ValueError('Provider changed a bound input')
    record_tool_time('provider_validation', time.monotonic()-finished)
    return result


class PerceptionTools:
    def __init__(self, plan, output, model_request, *, resume=False):
        self.plan = plan
        self.root = Path(output).resolve()
        self.manifest = Path(plan['manifest']).resolve()
        self.data = observations.load(self.manifest)
        self.model_request = model_request
        self.providers = plan['perception']['providers']
        self.limits = plan['perception']['max_calls']
        allowed = {'sam', 'wilor', 'foundationpose', 'moge', 'da3', 'geocalib', 'sam3d'}
        if not set(self.providers) <= allowed or set(self.limits) != set(self.providers):
            raise ValueError('Declare exactly the available providers and their call budgets')
        if {'moge','da3'}<=set(self.providers):
            raise ValueError('Freeze one depth provider per geometry version; do not silently mix or redraw')
        if any(type(n) is not int or n < 1 for n in self.limits.values()):
            raise ValueError('Positive host perception budgets required')
        self.counts = dict.fromkeys(self.providers, 0)
        self.hands = {}; self.objects = {}; self.masks = {}; self.images = []
        self.geometry = None
        self.gravity = None
        self._geocalib_status = None
        self.seed_evidence = None
        self.cache_context = None
        self.bindings = {str(self.manifest): digest(self.manifest)}
        self.source_operation = None
        if plan.get('source_task_card'):
            from .prelude_semantic_handoff import SourceOperation
            self.source_operation = SourceOperation(plan['source_task_card'], self.manifest)
            self.bindings[str(Path(self.source_operation.binding['path']).resolve())] = self.source_operation.binding['sha256']
        self.asset_catalog = {}
        if plan.get('asset_catalog'):
            catalog_path=Path(plan['asset_catalog']).resolve()
            if plan['input_sha256'].get(str(catalog_path))!=digest(catalog_path):
                raise ValueError('Asset names require a frozen geometry-only catalog')
            catalog=json.loads(catalog_path.read_text())
            if catalog.get('schema')!='dex-geometry-asset-names-v1':
                raise ValueError('Unknown geometry asset catalog')
            allowed_ids={a['object_id'] for a in self.data.get('object_assets',[])}
            for entry in catalog['assets']:
                if set(entry)!={'object_id','name'} or entry['object_id'] not in allowed_ids or not isinstance(entry['name'],str):
                    raise ValueError('Asset catalog may contain only declared geometry identities and names')
                self.asset_catalog[entry['object_id']]=entry['name']
            self.bindings[str(catalog_path)]=digest(catalog_path)
        for i, frame in enumerate(self.data['frames']):
            leaves = [frame['rgb']]
            depth = observations.depth_info(self.data, i)
            if depth: leaves.append(depth['file'])
            for name in leaves:
                path = relative_file(self.manifest.parent, name)
                self.bindings[str(path)] = digest(path)
        for asset in self.data.get('object_assets', []):
            path = relative_file(self.manifest.parent, asset['mesh'])
            self.bindings[str(path)] = digest(path)
        if plan.get('metric_manifest'):
            from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
            metric=Path(plan['metric_manifest']).resolve()
            assert_same_rgb(self.manifest,metric)
            supplied=load_manifest(metric)
            paths={metric}
            paths.update(relative_file(metric.parent,f[k]) for f in supplied['frames'] for k in ('rgb','depth'))
            paths.update(relative_file(metric.parent,a['mesh']) for a in supplied['object_assets'])
            hashes={str(p):digest(p) for p in paths}
            self.geometry=dict(manifest=str(metric),hashes=hashes, supplied=True)
            self.bindings.update(hashes)
        for provider, config in self.providers.items():
            required = {'python', 'input_sha256'} | ({'checkpoint'} if provider == 'sam' else {'source'})
            if provider == 'sam':required |= {'source','bpe','version'}
            if provider == 'wilor': required |= {'weights', 'device'}
            if provider == 'moge': required |= {'checkpoint','device','resolution_level','dependencies'}
            if provider == 'da3': required |= {'checkpoint','device','process_res','window_size'}
            if provider == 'geocalib': required |= {'weights','dependencies'}
            if provider == 'sam3d': required |= {'config'}
            optional = {'model_version','cuda_use_pci_index'} if provider == 'moge' else set()
            if not required <= set(config) or set(config) - required - optional:
                raise ValueError('Unknown or missing private provider configuration: '+provider)
            if provider == 'moge' and config.get('model_version',2) not in (2,3):
                raise ValueError('Unsupported MoGe model version')
            if provider in ('wilor','moge','da3') and config['device'] not in ('cpu', 'cuda:0'):
                raise ValueError('Use a declared full CPU or leased CUDA WiLoR backend')
            if not config['input_sha256'] or not Path(config['python']).is_file():
                raise ValueError('Provider environment and fixed source/weight bindings required')
            if {str(p) for p in provider_files(provider,config)} != set(config['input_sha256']):
                raise ValueError('Bind all actual provider source and weight files')
            for path, signature in config['input_sha256'].items():
                if digest(path) != signature: raise ValueError('Provider file changed: '+path)
                self.bindings[path] = signature
            if provider == 'sam' and str(Path(config['checkpoint']).resolve()) not in config['input_sha256']:
                raise ValueError('SAM checkpoint must be content-bound')
        policy = dict(providers=self.providers, max_calls=self.limits,
            mutable='New attributed estimates only; never original observations or published candidates',
            full_source_required=True, evaluation_access=False, input_sha256=self.bindings)
        if resume:
            if json.loads((self.root/'POLICY.json').read_text()) != policy:
                raise ValueError('Perception inputs, providers or budgets changed across resume')
            recovery=plan.get('cuda_admission_recovery')
            undispatched=plan.get('undispatched_provider_recovery')
            extension=plan.get('provider_allocation_extension')
            if recovery or undispatched or extension:
                self.limits=dict(self.limits)
            if recovery:
                for provider, failures in recovery.items():
                    if provider not in self.providers or not isinstance(failures,dict) or not failures:
                        raise ValueError('Bind CUDA admission failures to a configured provider')
                    for name, signature in failures.items():
                        job=self.root/name
                        log=job/'provider.log'
                        if (not re.fullmatch(provider+r'_\d{3}',name) or not log.is_file()
                                or digest(log)!=signature or 'No CUDA GPUs are available' not in log.read_text(errors='replace')
                                or json.loads((job/'EXECUTION.json').read_text())['state']!='provider_error'
                                or (job/'RESULT.json').exists()):
                            raise ValueError('Only verified CUDA initialization failures can restore provider allowance')
                    self.limits[provider]+=len(failures)
            if undispatched:
                for provider, requests in undispatched.items():
                    if provider not in self.providers or not isinstance(requests,dict) or not requests:
                        raise ValueError('Bind undispatched reservations to a configured provider')
                    for name, signature in requests.items():
                        job=self.root/name
                        if (not re.fullmatch(provider+r'_\d{3}',name) or digest(job/'REQUEST.json')!=signature
                                or any((job/file).exists() for file in ('provider.log','PROVIDER_ORIGIN.json','EXECUTION.json','RESULT.json'))):
                            raise ValueError('Only an exact reservation without provider execution may restore allowance')
                    self.limits[provider]+=len(requests)
            if extension:
                receipt=Path(extension['path'])
                if digest(receipt)!=extension['sha256']:
                    raise ValueError('Provider allocation extension receipt changed')
                allowance=json.loads(receipt.read_text())
                if (allowance['policy_sha256']!=digest(self.root/'POLICY.json')
                        or not isinstance(allowance['reason'],str) or not allowance['reason'].strip()):
                    raise ValueError('Bind additional calls to the original policy and a concrete new observation')
                for provider, additional in allowance['additional_calls'].items():
                    if provider not in self.providers or type(additional) is not int or additional<1:
                        raise ValueError('Use positive additional calls for an existing provider')
                    self.limits[provider]+=additional
            state = json.loads((self.root/'STATE.json').read_text())
            for name in ('hands', 'objects', 'masks', 'images', 'selected'):
                setattr(self, name, state[name])
            for name in ('geometry','gravity'):setattr(self,name,state.get(name))
            # Reservations persist before inference, including incomplete or failed calls.
            for provider in self.providers:
                folders = sorted(self.root.glob(provider+'_???'))
                base=self._load_cache(plan['perception_cache']).get('prior_provider_counts',{}).get(provider,0) if plan.get('perception_cache') else 0
                if [p.name for p in folders] != [f'{provider}_{i:03d}' for i in range(base,base+len(folders))]:
                    raise ValueError('Perception reservation history is discontinuous')
                self.counts[provider] = base+len(folders)
                if self.counts[provider] > self.limits[provider]: raise ValueError('Perception budget exceeded')
            for rows in (self.hands, self.objects, self.masks):
                for handle in rows: self._resolve(rows, handle)
            if plan.get('perception_cache'):
                self.cache_context=self._cache_public(self._load_cache(plan['perception_cache']))
            return
        self.root.mkdir(parents=True, exist_ok=False)
        dump(self.root/'POLICY.json', policy)
        initial = {name: plan.get(name) for name in ('hands','objects','seeds','masks')}
        if initial['seeds'] and initial['masks'] and not initial['objects']:
            from agent_retarget.rgbd.segmentation import observed_mask
            seed_data=json.loads(Path(initial['seeds']).read_text())
            if seed_data['observation_session_sha256']!=digest(plan['observation']):
                raise ValueError('Initial masks belong to another observation')
            for item in seed_data['objects']:
                observed_mask(self.manifest,initial['seeds'],initial['masks'],item['handle'])
                self.masks['input_mask_'+item['handle']]=self._seal({k:initial[k] for k in ('seeds','masks')})
        if initial['hands']:
            hand = json.loads(Path(initial['hands']).read_text())
            checked_hand = None
            if cache_path:=plan.get('hand_cache_receipt'):
                from agent_retarget.rgbd.perception_cache import reuse_hand_estimate

                cache_path=Path(cache_path).resolve()
                if plan['input_sha256'].get(str(cache_path))!=digest(cache_path):
                    raise ValueError('Bind the hand reuse receipt to this exact plan')
                cache=json.loads(cache_path.read_text())
                original=cache['files'][Path(initial['hands']).name]
                if (original['sha256']!=digest(initial['hands'])
                        or cache.get('target_manifest_sha256')!=digest(self.metric_manifest())):
                    raise ValueError('Retained hand reuse receipt belongs to another input')
                verified=self.root/'initial_hand_reuse'
                actual=reuse_hand_estimate(cache['source_manifest'],self.metric_manifest(),
                                           original['source'],verified)
                if actual!=cache:
                    raise ValueError('Retained hand reuse changed its source or camera evidence')
                checked_hand=dict(input_manifest_sha256=actual['target_manifest_sha256'])
            self._check_clock(hand,checked_hand)
            if hand.get('source') != 'estimated' or hand.get('mano_or_mocap_truth_loaded') is not False:
                raise ValueError('Initial hands must be attributed estimates of the selected input version')
            paths={'hands': initial['hands'],'metric_manifest': self.metric_manifest()}
            mesh=Path(initial['hands']).parent/'MANO_MESHES_CAMERA.npz'
            if mesh.is_file():
                if checked_hand and cache['files'][mesh.name]['sha256']!=digest(mesh):
                    raise ValueError('Retained hand mesh differs from its receipt')
                paths['mano_mesh']=mesh
            if checked_hand:
                paths['hand_cache_receipt']=cache_path
            self.hands['input_hands'] = self._seal(paths)
        from agent_retarget.rgbd.object_tracks import SCHEMA as OBJECT_COLLECTION, load as load_object_collection
        if initial['objects']:
            path = Path(initial['objects'])
            obj = json.loads(path.read_text())
            if obj.get('schema') == OBJECT_COLLECTION:
                metric = self.metric_manifest()
                load_object_collection(path, metric)
                if obj['observation_sha256'] != digest(plan['observation']):
                    raise ValueError('Initial object collection belongs to another observation')
                self.objects['input_object'] = self._seal(dict(objects=path, metric_manifest=metric))
            elif all(initial[k] for k in ('seeds','masks')):
                receipt = path.parent/'RECEIPT.json'
                self._check_clock(obj, json.loads(receipt.read_text()) if receipt.exists() else None)
                if obj.get('source') != 'estimated' or obj.get('ground_truth_motion_loaded') is not False:
                    raise ValueError('Initial objects must be attributed estimates of the selected input version')
                self.objects['input_object'] = self._seal(dict(
                    {k: initial[k] for k in ('objects','seeds','masks')}, metric_manifest=self.metric_manifest()))
                self.masks['input_mask'] = self._seal({k: initial[k] for k in ('seeds','masks')})
        self.selected = dict(hands='input_hands' if self.hands else None,
                             objects='input_object' if self.objects else None)
        if plan.get('perception_cache'):
            self._import_cache(plan['perception_cache'])
        self._save()

    def _load_cache(self, path):
        path=Path(path).resolve()
        if self.plan['input_sha256'].get(str(path))!=digest(path):
            raise ValueError('Perception cache must be frozen in the plan')
        cache=json.loads(path.read_text())
        if cache.get('schema')!='dex-estimated-provider-cache-v1' or cache.get('source_manifest_sha256')!=digest(self.manifest):
            raise ValueError('Cache belongs to another source')
        return cache

    @staticmethod
    def _cache_public(cache):
        from .perception_history import PerceptionHistory
        return dict(reason=cache['engineering_reason'],
            original_programs=PerceptionHistory(cache).overview(),
            reused_object_bindings=cache.get('object_bindings',{}),
            meaning='Earlier host failures remain in history. Use the current available handles; completed provider outputs were independently checked, not recomputed. No prior motion GT or robot solution is imported.')

    def _import_cache(self, path):
        """Reuse verified estimates after a host repair, never task answers/GT.

        The original provider executions and model sessions stay immutable.
        Reuse restores actual numerical artifacts; it does not rewrite their
        earlier tool feedback or refund their cost.
        """
        path=Path(path).resolve()
        cache=self._load_cache(path)
        self.cache_context=self._cache_public(cache)
        for provider,count in cache.get('prior_provider_counts',{}).items():
            if provider not in self.counts or type(count) is not int or not 0<=count<=self.limits[provider]:
                raise ValueError('Cached provider counters exceed the original numerical budget')
            self.counts[provider]=count
        from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
        def checked(row):
            for p,h in row['hashes'].items():
                if digest(p)!=h:raise ValueError('Cached provider artifact changed')
        geometry=cache.get('geometry')
        if geometry:
            checked(geometry)
            assert_same_rgb(self.manifest,geometry['manifest'])
            load_manifest(geometry['manifest'])
            self.geometry=geometry
            # Preserve actual estimator previews as observations on cache reuse.
            # Original RGB inspection still correctly reports no measured depth.
            for preview in sorted((Path(geometry['manifest']).parent/'previews').glob('*.jpg')):
                index=int(preview.stem)
                record=dict(image_handle='cached_depth_'+preview.stem,image_sha256=digest(preview),
                    frame_index=index,source_time_s=self.data['frames'][index]['source_time_s'],
                    kind='attributed_depth_preview_not_GT')
                self.images.append(dict(path=str(preview),record=record))
        gravity=cache.get('gravity')
        if gravity:
            checked(gravity)
            data=json.loads(Path(gravity['path']).read_text())
            if data['source_manifest_sha256']!=digest(self.metric_manifest()):
                raise ValueError('Cached gravity belongs to another metric input')
            self.gravity=gravity
        from agent_retarget.rgbd.segmentation import observed_mask, validate_observed_identity
        for handle,row in cache.get('masks',{}).items():
            paths=self._resolve({handle:row},handle)
            seed=json.loads(paths['seeds'].read_text())
            for item in seed['objects']:
                observed_mask(self.manifest,paths['seeds'],paths['masks'],item['handle'])
                validate_observed_identity(self.plan['observation'],paths['seeds'],item['handle'])
            self.masks['cached_'+handle]=row
        for kind,field in [('hands','hands'),('objects','objects')]:
            for handle,row in cache.get(kind,{}).items():
                paths=self._resolve({handle:row},handle)
                if digest(paths['metric_manifest'])!=digest(self.metric_manifest()):
                    raise ValueError('Cached motion uses another metric input')
                data=json.loads(paths[field].read_text())
                receipt=None
                if kind=='objects':
                    from agent_retarget.rgbd.object_tracks import SCHEMA,load
                    if data.get('schema')==SCHEMA:
                        # A collection has per-track receipts. Rebuild it through
                        # the existing validator, including every constituent.
                        data,_=load(paths['objects'],paths['metric_manifest'])
                    elif 'object_receipt' in paths:
                        receipt=json.loads(paths['object_receipt'].read_text())
                    else:
                        raise ValueError('Single object track lacks its provider receipt')
                self._check_clock(data,receipt)
                forbidden=('ground_truth_motion_loaded',) if kind=='objects' else ('mano_or_mocap_truth_loaded','object_truth_loaded')
                if data.get('source')!='estimated' or any(data.get(k) is not False for k in forbidden):
                    raise ValueError('Only raw attributed estimates may be reused')
                getattr(self,kind)['cached_'+handle]=row
        dump(self.root/'CACHE_REUSE.json',dict(cache=str(path),sha256=digest(path),
            original_sessions=cache['original_sessions'],prior_provider_cost=cache['prior_provider_cost'],
            new_inference=False,original_feedback_unchanged=True,task_success=None))

    def _save(self):
        started = time.monotonic()
        dump(self.root/'STATE.json', {k:getattr(self,k) for k in ('hands','objects','masks','images','selected','geometry','gravity')})
        record_tool_time('publication', time.monotonic()-started)

    def _seal(self, paths):
        return dict(paths={k:str(Path(p).resolve()) for k,p in paths.items()},
                    hashes={k:digest(p) for k,p in paths.items()})

    def _resolve(self, rows, handle):
        if handle not in rows: raise ToolFeedbackError('Unknown or incomplete perception handle')
        row = rows[handle]
        for key,path in row['paths'].items():
            if digest(path) != row['hashes'][key]: raise ValueError('Perception artifact changed')
        return {k:Path(p) for k,p in row['paths'].items()}

    def resolve(self, hand_handle, object_handle):
        hand=self._resolve(self.hands,hand_handle);objects=self._resolve(self.objects,object_handle)
        metric=self.metric_manifest()
        current = digest(metric)
        stale = []
        if not self._hand_metric_compatible(hand,metric):
            stale.append(hand_handle)
        if not self._object_metric_compatible(objects,metric):
            stale.append(object_handle)
        if stale:
            raise ToolFeedbackError(f'Estimate {", ".join(stale)} does not use the current camera/depth '
                f'version {current[:12]}. Use perception_inventory to find matching estimates or rerun the affected provider. '
                'Reuse matching estimates and original mask/RGB evidence.')
        hand=self._rebind_hand_assets(hand,metric)
        result={**hand,**objects}
        if metric!=self.manifest:result['metric_manifest']=metric
        evidence=self.multiview_rgbd_seal()
        if evidence:result['multiview_rgbd']=evidence
        return result

    def multiview_rgbd_seal(self):
        if not self.geometry:return None
        metadata=Path(self.geometry['manifest']).parent/'GEOMETRY.json'
        if not metadata.is_file():return None
        signature=self.geometry['hashes'].get(str(metadata))
        if signature is None and self.geometry.get('supplied'):
            return None  # An adjacent provider sidecar is outside the declared inputs.
        if signature!=digest(metadata):raise ValueError('Depth workflow metadata changed')
        path=json.loads(metadata.read_text()).get('estimated_multiview_rgbd')
        if path:
            path=Path(path)
            if self.geometry['hashes'].get(str(path))!=digest(path):raise ValueError('Full multiview handoff changed')
            return path
        return None

    def rgbd_evidence(self):
        path=self.multiview_rgbd_seal()
        if not path:raise ToolFeedbackError('Complete calibrated joint multiview depth before inspecting its quality; a no-D route has no depth evidence')
        if not hasattr(self,'_rgbd_viewer'):
            from .multiview_depth_evidence import DepthEvidence
            self._rgbd_viewer=DepthEvidence(path,self.root/'rgbd_evidence')
        return self._rgbd_viewer

    def inspect_multiview_rgbd(self,frame_index,camera_ids,question):
        viewer=self.rgbd_evidence();result=viewer.inspect(frame_index,camera_ids,question)
        row=result['image'];self.images.append(dict(path=str(viewer.paths([row['image_handle']])[0]),record=row));self._save()
        return result

    def inspect_rgbd_consistency(self,frame_indices):
        tool=next(t for t in self.rgbd_evidence().tools() if t.name=='inspect_rgbd_consistency')
        return tool.function(frame_indices)

    def _hand_metric_compatible(self,paths,metric):
        original=Path(paths.get('metric_manifest',self.manifest))
        if digest(original)==digest(metric):return True
        # Registering an object asset can republish the sensor package. WiLoR
        # consumed the frames and calibration, so reuse its exact estimates
        # if those inputs stayed byte-for-byte equivalent.
        try:
            first, second = load_manifest(original), load_manifest(metric)
            first.pop('object_assets')
            second.pop('object_assets')
            inputs = ('rgb','depth')
            if len(first['frames'])==len(second['frames']):
                for a,b in zip(first['frames'],second['frames'],strict=True):
                    for key in inputs:
                        a[key]=digest(relative_file(original.parent,a[key]))
                        b[key]=digest(relative_file(Path(metric).parent,b[key]))
                if first==second:
                    return True
        except (ValueError, OSError):
            pass
        data=json.loads(paths['hands'].read_text())
        if data.get('depth_independent_multiview') is not True or data.get('metric_depth_used') is not False:
            return False
        from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
        from agent_retarget.rgbd.rgbd_contract import intrinsics_at
        assert_same_rgb(original,metric)
        first=observations.load(original);second=observations.load(metric)
        import numpy as np
        # Image-only triangulation survives a later depth estimate only when
        # every actual camera parameter and original RGB frame is unchanged.
        return (first['camera'].get('T_world_camera')==second['camera'].get('T_world_camera') and
            all(np.array_equal(intrinsics_at(first,i),intrinsics_at(second,i)) for i in range(len(first['frames']))))

    def _object_metric_compatible(self,paths,metric):
        from agent_retarget.rgbd.object_tracks import SCHEMA, compatible_manifest

        original=paths.get('metric_manifest',self.manifest)
        if digest(original)==digest(metric):
            return True
        data=json.loads(paths['objects'].read_text())
        if data.get('schema')==SCHEMA:
            return False  # Compose a new collection on the updated asset set.
        ids={item['object_id'] for frame in data['frames'] for item in frame['object_estimates']}
        return bool(ids) and compatible_manifest(original,metric,ids)

    def _rebind_hand_assets(self, paths, metric):
        """Preserve WiLoR outputs and publish the sensor-equivalence receipt used downstream."""
        original=Path(paths.get('metric_manifest',self.manifest))
        if digest(original)==digest(metric) or 'mano_mesh' not in paths:
            return paths
        estimate=paths['hands']
        data=json.loads(estimate.read_text())
        if data.get('depth_independent_multiview') is True:
            return paths  # Image triangulation has its separate calibration witness.
        from agent_retarget.rgbd.perception_cache import reuse_hand_estimate
        if data.get('input_manifest_sha256')!=digest(original):
            from agent_retarget.rgbd.estimate_inspection import hand_binding

            receipt=hand_binding(original,load_manifest(original),estimate,data)
            cached=json.loads(receipt.read_text())
            source=cached['files'][estimate.name]
            if digest(source['source'])!=source['sha256']:
                raise ToolFeedbackError('Original WiLoR cache source changed')
            original,estimate=Path(cached['source_manifest']),Path(source['source'])
        folder=self.root/'hand_asset_rebindings'/digest(estimate)/digest(metric)
        receipt=folder/'CACHE_REUSE.json'
        if not receipt.exists():
            reuse_hand_estimate(original,metric,estimate,folder)
        return dict(paths,hands=folder/estimate.name,mano_mesh=folder/paths['mano_mesh'].name,
                    metric_manifest=metric,hand_cache_receipt=receipt)

    def metric_manifest(self):
        if self.geometry:
            if any(digest(p)!=h for p,h in self.geometry['hashes'].items()):raise ValueError('Estimated geometry changed')
            return Path(self.geometry['manifest'])
        return self.manifest

    def gravity_path(self):
        if self.plan.get('calibration_frame_convention'):
            from agent_retarget.rgbd.gravity_evidence import resolve
            return resolve(self.plan,self.metric_manifest,self.root,
                lambda:(_ for _ in ()).throw(ValueError('Known frame cannot use visual fallback')))
        if self.gravity:
            if any(digest(p)!=h for p,h in self.gravity['hashes'].items()):raise ValueError('Gravity evidence changed')
            path=Path(self.gravity['path'])
        elif self.plan.get('gravity'):path=Path(self.plan['gravity'])
        else:raise ToolFeedbackError('Estimate visual gravity before constructing a support scene')
        value=json.loads(path.read_text())
        metric=self.metric_manifest()
        if value['source_manifest_sha256']!=digest(metric):
            base=self.plan.get('gravity_metric_manifest')
            if base and value['source_manifest_sha256']==digest(base):
                from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
                from agent_retarget.rgbd.rgbd_contract import intrinsics_at
                import numpy as np

                assert_same_rgb(base,metric)
                before, after=load_manifest(base),load_manifest(metric)
                if all(np.array_equal(intrinsics_at(before,i),intrinsics_at(after,i)) for i in range(len(before['frames']))):
                    rebound=self.root/'gravity_bindings'/digest(metric)/'GRAVITY.json'
                    dump(rebound,dict(value,source_manifest_sha256=digest(metric),
                                       original_gravity_sha256=digest(path)))
                    return rebound
            raise ToolFeedbackError('Gravity must be estimated with the same camera/depth input version')
        return path

    def estimate_gravity(self,reason):
        if self.plan.get('calibration_frame_convention'):
            from agent_retarget.rgbd.gravity_evidence import load
            value=load(self.gravity_path(),self.metric_manifest())
            return dict(direction_camera=value['direction_camera'],authority=value['authority'],
                schema=value['schema'],new_model_calls=0,calibration_values_changed=False,
                note='Supplied frame used; optional model gravity cannot override it')
        metric=self.metric_manifest();data=load_manifest(metric)
        if self.gravity:raise ToolFeedbackError('Retain the completed visual gravity estimate')
        readiness = self.gravity_provider_status()
        if readiness.get('timed_out'):
            cfg = self.providers['geocalib']
            report = self.root/'GEOCALIB_PREFLIGHT_RECOVERY.json'
            if not report.is_file():
                recovered = geocalib_readiness(cfg, timeout=45)
                dump(report,dict(first=readiness,retry=recovered))
            self._geocalib_status = json.loads(report.read_text())['retry']
            readiness = self._geocalib_status
        if not readiness['available']:
            raise ToolFeedbackError(readiness['reason']+'. Use another configured support method or report this dependency.')
        cfg=self.providers['geocalib']
        prior=None
        for timeout in (120,240):
            folder=self._reserve('geocalib',dict(reason=reason,metric_manifest_sha256=digest(metric),
                retry_of=prior,timeout_s=timeout))
            try:
                run_provider('geocalib',cfg,folder,'agent_retarget.rgbd.gravity',
                    ['--manifest',metric,'--output',folder/'predictions','--weights',cfg['weights'],
                     '--provider-source',cfg['source'],'--provider-deps',cfg['dependencies']],self.bindings,timeout_s=timeout)
                break
            except ToolFeedbackError:
                if prior or not json.loads((folder/'EXECUTION.json').read_text()).get('timed_out'):
                    raise
                prior=folder.name
        path=folder/'predictions'/data['sequence_id']/'GRAVITY.json';value=json.loads(path.read_text())
        self.gravity=dict(path=str(path),hashes={str(p):digest(p) for p in path.parent.rglob('*') if p.is_file()})
        self._save()
        return {k:value[k] for k in ('direction_camera','p95_sample_direction_deviation_deg','sign_convention','source_frame_count')}

    def gravity_provider_status(self):
        if self.plan.get('calibration_frame_convention') or self.gravity:
            return dict(available=True)
        if 'geocalib' not in self.providers:
            return dict(available=False, reason='GeoCalib is not configured')
        if self._geocalib_status is None:
            self._geocalib_status = geocalib_readiness(self.providers['geocalib'])
        return dict(self._geocalib_status)

    def current(self):
        if not all(self.selected.values()):
            raise ToolFeedbackError('Estimate and select full-source hands and object motion before constructing a candidate')
        return self.resolve(self.selected['hands'], self.selected['objects'])

    def inspectable(self):
        """Read available evidence independently of the complete solve input."""
        metric = self.metric_manifest()
        result = dict(metric_manifest=metric)
        for kind, rows in (('hands', self.hands), ('objects', self.objects)):
            handle = self.selected[kind]
            if not handle and len(rows) == 1:
                handle = next(iter(rows))
            if not handle:
                continue
            paths = self._resolve(rows, handle)
            compatible=self._hand_metric_compatible if kind=='hands' else self._object_metric_compatible
            if not compatible(paths,metric):
                raise ToolFeedbackError('Inspection estimates use another camera/depth version')
            if kind=='hands':
                paths=self._rebind_hand_assets(paths,metric)
            result[kind] = paths[kind]
        if not any(k in result for k in ('hands', 'objects')):
            raise ToolFeedbackError('No unambiguous estimate is available; inspect original RGB/Depth or select estimates first')
        return result

    def select(self, hand_handle, object_handle, reason):
        paths = self.resolve(hand_handle, object_handle)
        hand = json.loads(paths['hands'].read_text())
        self.selected = dict(hands=hand_handle, objects=object_handle)
        self._save()
        return dict(selected=self.selected, reason=reason, frames=len(hand['frames']),
            coverage=self.coverage(hand), existing_candidates_changed=False,
            physical_reference_complete=False)

    def combine_objects(self, object_handles, reason):
        from agent_retarget.rgbd.object_tracks import compose
        if not object_handles or len(set(object_handles)) != len(object_handles):
            raise ToolFeedbackError('Choose distinct complete object-track handles')
        bindings=[]
        for handle in object_handles:
            self._resolve(self.objects,handle)
            bindings.append(self.objects[handle])
        try:
            value,_=compose(self.metric_manifest(),self.plan['observation'],bindings,self.manifest)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        value['observation_path']=str(Path(self.plan['observation']).resolve())
        handle=f'object_collection_{len(list(self.root.glob("object_collection_*"))):03d}'
        folder=self.root/handle;folder.mkdir()
        dump(folder/'REQUEST.json',dict(object_handles=object_handles,reason=reason))
        path=folder/'ESTIMATED_OBJECT_REFERENCE.json';dump(path,value)
        self.objects[handle]=self._seal(dict(objects=path,metric_manifest=self.metric_manifest()))
        self._save()
        return dict(object_handle=handle,object_ids=list(value['object_handles']),
            frames=len(value['frames']),all_declared_objects_preserved=True,
            missing_estimates_preserved=True,physical_reference_complete=False)

    def repair_object_window(self, parent_handle, replacement_handle, start_frame, end_frame, reason):
        """Replace only the requested source interval, preserving both immutable inputs."""
        parent=self._resolve(self.objects,parent_handle)
        replacement=self._resolve(self.objects,replacement_handle)
        metric=self.metric_manifest()
        if (parent_handle==replacement_handle or any(
                digest(paths.get('metric_manifest',self.manifest))!=digest(metric) or
                not {'object_receipt','seeds','masks'}<=paths.keys() for paths in (parent,replacement))):
            raise ToolFeedbackError('Choose two distinct individual estimates on the current asset and camera/depth version')
        original, patch = (json.loads(paths['objects'].read_text()) for paths in (parent,replacement))
        from agent_retarget.rgbd.object_tracks import splice_window
        try:
            updated=splice_window(original,patch,start_frame,end_frame)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        lineage=dict(parent=dict(path=str(parent['objects']),sha256=digest(parent['objects'])),
                     replacement=dict(path=str(replacement['objects']),sha256=digest(replacement['objects'])),
                     start_frame=start_frame,end_frame=end_frame,reason=reason)
        handle='object_window_'+hashlib.sha256(json.dumps(lineage,sort_keys=True).encode()).hexdigest()[:20]
        folder=self.root/handle
        folder.mkdir(exist_ok=True)
        path=folder/'ESTIMATED_OBJECT_REFERENCE.json'
        receipt=folder/'RECEIPT.json'
        if not path.is_file():
            dump(path,dict(updated,bounded_window_revision=lineage))
        dump(receipt,dict(lineage,input_manifest_sha256=digest(metric),method='bounded_object_track_repair'))
        self.objects[handle]=self._seal(dict(objects=path,object_receipt=receipt,metric_manifest=metric,
                                             seeds=parent['seeds'],masks=parent['masks']))
        self._save()
        return dict(object_handle=handle,review_frames=updated['repair_review_frames'],
                    replaced_frames=[start_frame,end_frame],frames_with_pose=sum(bool(f['object_estimates']) for f in updated['frames']))

    @staticmethod
    def coverage(data):
        return {s:sum(any(h['side_estimate']==s for h in f['hands']) for f in data['frames'])
                for s in ('left','right')}

    def inventory(self):
        """Current immutable handle identities, including newly produced tracks.

        A session's initial context is a snapshot; querying this tool avoids
        treating stale selections or re-prefixed cache handles as live state.
        """
        assets=observations.load(self.metric_manifest()).get('object_assets', [])
        tracks=[]
        for handle in self.objects:
            paths=self._resolve(self.objects,handle)
            data=json.loads(paths['objects'].read_text())
            ids=sorted({o['object_id'] for frame in data['frames'] for o in frame['object_estimates']})
            observed=data.get('object_handles',{})
            if not observed and len(ids)==1:
                observed={ids[0]:data.get('initial_mask_provenance',{}).get('object_handle')}
            tracks.append(dict(handle=handle,object_ids=ids,observed_identities=observed,
                frames=len(data['frames']),all_declared_objects=set(ids)=={a['object_id'] for a in assets}))
        hands=[]
        for handle in self.hands:
            paths=self._resolve(self.hands,handle);data=json.loads(paths['hands'].read_text())
            hands.append(dict(handle=handle,frames=len(data['frames']),coverage=self.coverage(data)))
        identities={}
        for handle in self.masks:
            paths=self._resolve(self.masks,handle)
            for item in json.loads(paths['seeds'].read_text())['objects']:
                identities.setdefault(item['handle'],dict(handle=item['handle'],description=item.get('description'),mask_handles=[]))['mask_handles'].append(handle)
        return dict(selected=dict(self.selected),hand_estimates=hands,object_estimates=tracks,observed_objects=list(identities.values()),
            gravity_provider=self.gravity_provider_status(),
            mask_handles=list(self.masks),calls_used=dict(self.counts),calls_limit=dict(self.limits),
            geometry_assets=[dict(handle=f'asset_{i:03d}',object_id=a['object_id'],name=self.asset_catalog.get(a['object_id'])) for i,a in enumerate(assets)],
            note='Read-only current state. Select an existing complete collection, or combine one track per declared asset; cached handle names are opaque and must not be guessed.')

    def context(self):
        assets=(load_manifest(self.metric_manifest())['object_assets'] if self.geometry
            else self.data.get('object_assets',[]))
        return dict(providers=list(self.providers), max_calls=self.limits,
            engineering_continuation=self.cache_context,
            current_inventory=self.inventory(),
            camera_calibration={k:self.data['camera'][k] for k in ('intrinsics','T_world_camera','width','height') if k in self.data['camera']},
            per_frame_calibration=dict(all_intrinsics_provided=all('intrinsics' in f or 'intrinsics' in self.data['camera'] for f in self.data['frames']),
                first_intrinsics=self.data['frames'][0].get('intrinsics',self.data['camera'].get('intrinsics')),
                source=self.data['frames'][0].get('calibration_source',self.data['camera'].get('calibration_source'))),
            observation_layers=dict(original='Source RGB inspection reports only original measured depth; absent depth remains null.',
                derived='Available MoGe depth is a separate estimated input, used by hand/object/scene tools and shown in attributed previews. Null original depth does not mean the derived input was lost.',
                calibration='Provided numerical camera calibration is reused; generic historical tool descriptions about missing calibration do not override the actual input values.'),
            metric_geometry_available=self.geometry is not None or self.data['schema_version']=='dex-rgbd-input-v1',
            metric_geometry_attribution=(observations.context(load_manifest(self.metric_manifest()))
                if self.geometry else None),
            initial_hand_handles=list(self.hands), initial_object_handles=list(self.objects),
            initial_mask_handles=list(self.masks), selected=self.selected,
            geometry_assets=[dict(handle=f'asset_{i:03d}', object_id=a['object_id'], name=self.asset_catalog.get(a['object_id']), source=a.get('source','declared_asset'))
                for i,a in enumerate(assets)],
            scope='SAM uses RGB. MoGe can estimate absent depth/calibration, preserving provided depth. WiLoR/FoundationPose consume the selected attributed metric version. Geometry assets remain explicit; no motion truth.',
            estimated_only=True, task_success=None)

    def _operation_request(self, phase_id, module, *, frames=()):
        if phase_id is None:
            return {}
        if self.source_operation is None:
            raise ToolFeedbackError('This input has no reviewed source operation card')
        return dict(source_operation=self.source_operation.request(phase_id,module,frames=frames))

    def _reserve(self, provider, request):
        if provider not in self.providers: raise ToolFeedbackError('Requested provider is not configured')
        if self.counts[provider] >= self.limits[provider]: raise ToolFeedbackError('Perception call budget exhausted')
        cfg = self.providers[provider]
        if ((provider in ('foundationpose','sam','sam3d') or cfg.get('device') == 'cuda:0')
                and not os.environ.get('DEX_RGBD_GPU_LEASE') and not os.environ.get('DEX_STAGE_GPU_WORK')):
            raise InfrastructureToolError('Host GPU leasing is not configured; suspend this stage before another model request')
        for path, signature in self.bindings.items():
            if digest(path) != signature: raise ValueError('Frozen input/provider changed')
        serial = self.counts[provider]; self.counts[provider] += 1
        folder = self.root/f'{provider}_{serial:03d}'; folder.mkdir()
        dump(folder/'REQUEST.json', request)
        dump(self.root/'COUNTS.json', self.counts)
        return folder

    def _run(self, provider, folder, module, arguments):
        return run_provider(provider,self.providers[provider],folder,module,arguments,self.bindings)

    def _metric_inputs(self, folder):
        """Export only declared sensor/asset files, byte-for-byte, for old frontends."""
        started = time.monotonic()
        manifest=self.metric_manifest();metric = load_manifest(manifest)
        target = folder/'sensors'/'source'; target.mkdir(parents=True)
        leaves = {f[k] for f in metric['frames'] for k in ('rgb','depth')}
        leaves.update(a['mesh'] for a in metric['object_assets'])
        for name in sorted(leaves):
            source = relative_file(manifest.parent,name); destination = target/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            # Existing frontend rejects symlinks escaping its sequence root.
            # Copy only explicitly declared leaves, not adjacent dataset annotations.
            shutil.copyfile(source, destination)
            if digest(destination) != digest(source): raise ValueError('Sensor export differs')
        for name in ('INPUT.json','OBJECT_INPUT.json'): shutil.copyfile(manifest,target/name)
        dump(folder/'COHORT.json', dict(rows=[dict(sequence='source',split='development',selected_frames=len(metric['frames']))]))
        dump(folder/'DOWNLOAD_STATUS.json', dict(state='complete'))
        record_tool_time('input_preparation', time.monotonic()-started)
        return target

    def estimate_hands(self, reason, phase_id=None):
        load_manifest(self.metric_manifest())  # Check before reserving a costly call.
        operation=self._operation_request(phase_id,'tracking')
        folder = self._reserve('wilor',dict(reason=reason,whole_source=True,**operation))
        self._metric_inputs(folder/'input')
        cfg = self.providers['wilor']
        self._run('wilor',folder,'agent_retarget.rgbd.wilor_frontend',
            ['--source',cfg['source'],'--weights',cfg['weights'],'--data',folder/'input',
             '--output',folder/'predictions','--device',cfg['device']])
        path = folder/'predictions/source/ESTIMATED_HAND_REFERENCE.json'
        data = json.loads(path.read_text()); self._check_clock(data)
        if data.get('source') != 'estimated' or data.get('mano_or_mocap_truth_loaded') is not False:
            raise ValueError('Provider did not return attributed hand estimates')
        handle = folder.name
        self.hands[handle] = self._seal({'hands':path,
            'metric_manifest':self.metric_manifest(),
            'mano_mesh':path.parent/'MANO_MESHES_CAMERA.npz',
            'receipt':folder/'predictions/FRONTEND_RECEIPT.json'})
        result = dict(hand_handle=handle,frames=len(data['frames']),
            coverage=self.coverage(data),
            coordinate_frame='camera',estimated_only=True,physical_reference_complete=False,**operation)
        dump(folder/'RESULT.json',result)
        self._save()
        return result

    def segment_object(self, object_handle, frame_index, box_xyxy, reason, point_prompts=None, description=None, phase_id=None):
        import hashlib
        from agent_retarget.rgbd.segmentation import export_reference_seed, observed_seed_indices
        from agent_retarget.rgbd.segmentation import validate_source_prompt, verify_sam_seed_output

        if not isinstance(object_handle,str) or not re.fullmatch(r'object_[0-9]+',object_handle):
            raise ToolFeedbackError('Select a unique object_N identity for SAM')
        if type(frame_index) is not int or not 0<=frame_index<len(self.data['frames']):
            raise ToolFeedbackError('Choose a valid original source frame')
        rgb=relative_file(self.manifest.parent,self.data['frames'][frame_index]['rgb'])
        if self.seed_evidence is not None:
            request=self.seed_evidence(frame_index,self.bindings.get(str(rgb)))
        else:
            request=self.model_request()
        public = json.loads(Path(request).read_text())
        seen = public.get('attached_images',public['context'].get('attached_images',[]))
        if frame_index not in observed_seed_indices(seen,{frame_index:self.bindings.get(str(rgb))}):
            raise ToolFeedbackError('Choose a frame already attached to this model request; newly requested images arrive next round')
        points = [] if point_prompts is None else point_prompts
        try:
            validate_source_prompt(rgb,self.data['camera']['width'],self.data['camera']['height'],box_xyxy,points)
        except (ValueError, OSError) as exc:
            raise ToolFeedbackError(str(exc)) from exc
        # New instances discovered during reconstruction are legitimate input
        # evidence. Re-prompting an existing instance cannot change its identity.
        known={o['handle']:o['description'] for o in json.loads(Path(self.plan['observation']).read_text())['value']['objects']}
        for mask_handle in self.masks:
            binding=self._resolve(self.masks,mask_handle)
            for item in json.loads(binding['seeds'].read_text())['objects']:
                if item.get('description'):
                    if item['handle'] in known and known[item['handle']]!=item['description']:
                        raise ToolFeedbackError('Existing visual identity descriptions disagree')
                    known[item['handle']]=item['description']
        if object_handle in known:
            if description is not None and description!=known[object_handle]:
                raise ToolFeedbackError('Do not reassign an existing observed object identity')
            description=known[object_handle]
        elif not isinstance(description,str) or not description.strip():
            raise ToolFeedbackError('Describe the newly visible object and use an unused object_N handle')
        operation=(dict(source_operation=self.source_operation.tracking_context(frame_index,phase_id))
                   if self.source_operation else self._operation_request(phase_id,'tracking',frames=[frame_index]))
        signature=hashlib.sha256(json.dumps(
            [self.bindings[str(self.manifest)],self.bindings[str(rgb)],object_handle,frame_index,
             [float(x) for x in box_xyxy],[[[float(x) for x in p['xy']],p['label']] for p in points],
             self.providers['sam']['input_sha256']],sort_keys=True).encode()).hexdigest()
        for previous in self.root.glob('sam_*/EMPTY_SEED.json'):
            if json.loads(previous.read_text()).get('seed_signature')==signature:
                raise ToolFeedbackError('This exact SAM seed returned an empty mask. Change the source frame or prompt before retrying.')
        folder = self._reserve('sam',dict(object_handle=object_handle,frame_index=frame_index,box_xyxy=box_xyxy,
            point_prompts=points,description=description,reason=reason,seed_signature=signature,**operation))
        export_reference_seed(self.manifest,self.plan['observation'],object_handle,frame_index,box_xyxy,
            request,self.bindings,folder/'seed',reason,point_prompts=points,description=description)
        seed_path=folder/'seed/SEEDS.json'
        mask_path=folder/'mask/MASKS.json'
        try:
            self._run('sam',folder,'agent_retarget.rgbd.segmentation',
                ['segment','--seeds',seed_path,'--checkpoint',self.providers['sam']['checkpoint'],
                 '--source',self.providers['sam']['source'],'--bpe',self.providers['sam']['bpe'],
                 '--version',self.providers['sam']['version'],'--output',folder/'mask'])
        except ToolFeedbackError:
            rejection=folder/'mask/SEED_REJECTION.json'
            if rejection.is_file() and json.loads(rejection.read_text())==dict(
                    seeds_sha256=digest(seed_path),object_handle=object_handle,reason='empty_mask'):
                dump(folder/'EMPTY_SEED.json',dict(seed_signature=signature,reason='empty_mask'))
                raise ToolFeedbackError('SAM returned an empty mask. Change the source frame or prompt before retrying.') from None
            raise
        try:
            mask_pixels=verify_sam_seed_output(self.manifest,seed_path,mask_path,object_handle,
                self.data['camera']['width'],self.data['camera']['height'])
        except (ValueError, OSError) as exc:
            raise ToolFeedbackError(f'SAM returned an unusable seed: {exc}') from exc
        handle = folder.name
        self.masks[handle] = self._seal({'seeds':seed_path,'masks':mask_path})
        overlay = folder/'mask'/(object_handle+'_overlay.jpg')
        image = dict(image_handle=handle+'_overlay',image_sha256=digest(overlay),frame_index=frame_index,
            source_time_s=self.data['frames'][frame_index]['source_time_s'],kind='estimated_segmentation_not_GT')
        self.images.append(dict(path=str(overlay),record=image))
        result = dict(mask_handle=handle,object_handle=object_handle,frame_index=frame_index,
            mask_pixels=mask_pixels,image=image,physical_reference_complete=False,**operation)
        dump(folder/'RESULT.json',result)
        self._save()
        return result

    def track_object(self, mask_handle, asset_handle, reason, phase_id=None, hand_handle=None, depth_reliable=None):
        rgb_preferred=self.plan.get('prelude_orientation_check',False) and depth_reliable is False
        result=self._track_seed(mask_handle,asset_handle,reason,phase_id,hand_handle,rgb_preferred=rgb_preferred)
        if self.plan.get('prelude_orientation_check') and result['frames_with_pose']<result['frames']:
            from .prelude_seed_recovery import recover_object
            return recover_object(self,result,mask_handle,asset_handle,reason,phase_id,hand_handle,
                                  rgb_preferred=rgb_preferred)
        return result

    def _track_seed(self, mask_handle, asset_handle, reason, phase_id, hand_handle, *, recovery=None,rgb_preferred=False):
        from hashlib import sha256
        from agent_retarget.rgbd.foundationpose_adapter import preflight_observed_seed

        metric_path=self.metric_manifest()
        try:
            metric=load_manifest(metric_path)
        except ValueError as exc:
            raise ToolFeedbackError(f'FoundationPose requires the current registered metric input: {exc}') from exc
        assets={f'asset_{i:03d}':i for i in range(len(metric['object_assets']))}
        if asset_handle not in assets: raise ToolFeedbackError('Choose a declared geometry asset')
        binding=self._resolve(self.masks,mask_handle)
        seeds=json.loads(binding['seeds'].read_text())['objects']
        if mask_handle.startswith('input_mask_'):
            seeds=[s for s in seeds if s['handle']==mask_handle[len('input_mask_'):]]
        if len(seeds)!=1:raise ToolFeedbackError('Select one attributed object mask for tracking')
        seed=seeds[0]
        try:
            preflight=preflight_observed_seed(self.manifest,metric_path,metric,self.data,
                binding['seeds'],binding['masks'],seed['handle'],metric['object_assets'][assets[asset_handle]],
                allow_rgb=self.plan.get('prelude_orientation_check',False),rgb_preferred=rgb_preferred)
        except (ValueError, OSError) as exc:
            raise ToolFeedbackError(str(exc)) from exc
        operation=(dict(source_operation=self.source_operation.tracking_context(preflight['seed_frame_index'],phase_id))
                   if self.source_operation else self._operation_request(phase_id,'tracking'))
        asset = metric['object_assets'][assets[asset_handle]]
        preferred_hand=hand_handle or self.selected.get('hands')
        eligible = ([preferred_hand] if preferred_hand else list(self.hands)) if self.plan.get('prelude_orientation_check') else []
        hand_paths = [self._resolve(self.hands,h) for h in eligible]
        compatible = [paths for paths in hand_paths if self._hand_metric_compatible(paths,metric_path)]
        if hand_handle and not compatible:
            raise ToolFeedbackError('Choose a hand estimate using the current camera and depth inputs')
        hand_path = compatible[-1]['hands'] if len(compatible)==1 else None
        camera_grid=self.plan.get('rgb_support_map') if self.plan.get('prelude_orientation_check') else None
        if camera_grid:
            camera_path=Path(camera_grid['path'])
            if not camera_path.is_file() or digest(camera_path)!=camera_grid['sha256']:
                raise ToolFeedbackError('Tracking calibration changed. Use the current source camera binding before dispatch.')
            calibrated=json.loads(camera_path.read_text())
            if calibrated.get('source_manifest_sha256')!=digest(self.manifest):
                raise ToolFeedbackError('Tracking calibration belongs to another source camera clock or image version.')
            if pixels:=calibrated.get('pixel_transform_binding'):
                path=Path(pixels['path'])
                if not path.is_file() or digest(path)!=pixels['sha256']:
                    raise ToolFeedbackError('Tracking pixel transform changed. Restore the registered RGB, masks and depth grid.')
        dispatch_key = sha256(json.dumps([digest(metric_path), preflight['mask_sha256'],
            preflight['seed_frame_index'], asset,
            digest(relative_file(metric_path.parent, asset['mesh'])),
            self.providers['foundationpose']['input_sha256'],
            self.plan.get('prelude_orientation_check', False),operation,
            digest(hand_path) if hand_path else None,
            *([rgb_preferred,recovery] if rgb_preferred or recovery else []),
            *([camera_grid] if camera_grid else [])], sort_keys=True).encode()).hexdigest()
        for previous in self.root.glob('foundationpose_*/RESULT.json'):
            cached=json.loads(previous.read_text())
            if cached.get('dispatch_key')==dispatch_key:
                self._resolve(self.objects,cached['object_handle'])
                return dict(cached,reused=True)
        folder=self._reserve('foundationpose',dict(mask_handle=mask_handle,asset_handle=asset_handle,
            reason=reason,seed_preflight=preflight,dispatch_key=dispatch_key,**operation))
        self._metric_inputs(folder/'input')
        dump(folder/'PLAN.json',dict(cases=[dict(sequence='source',asset_index=assets[asset_handle],
            seed_manifest=str(binding['seeds']),mask_manifest=str(binding['masks']),object_handle=seed['handle'],
            observation_manifest=str(self.manifest),compare_seed=self.plan.get('prelude_orientation_check',False),
            short_window=self.plan.get('prelude_orientation_check',False),
            rgb_preferred=rgb_preferred,
            **(dict(tracking_camera=camera_grid) if camera_grid else {}),
            hand_reference=dict(path=str(hand_path),sha256=digest(hand_path)) if hand_path else None,
            **operation,**(recovery or {}))]))
        self._run('foundationpose',folder,'agent_retarget.rgbd.object_frontend',
            ['--foundationpose',self.providers['foundationpose']['source'],'--sensors',folder/'input/sensors',
             '--plan',folder/'PLAN.json','--output',folder/'predictions'])
        path=folder/'predictions/source/ESTIMATED_OBJECT_REFERENCE.json'
        data=json.loads(path.read_text())
        receipt=path.parent/'RECEIPT.json'
        self._check_clock(data, json.loads(receipt.read_text()))
        if data.get('source')!='estimated' or data.get('ground_truth_motion_loaded') is not False:
            raise ValueError('Provider did not return attributed object estimates')
        handle=folder.name
        self.objects[handle]=self._seal(dict(objects=path,object_receipt=receipt,metric_manifest=self.metric_manifest(),**binding))
        result=dict(object_handle=handle,dispatch_key=dispatch_key,frames=len(data['frames']),seed_frame_index=data['seed_frame_index'],
            frames_with_pose=sum(bool(f['object_estimates']) for f in data['frames']),
            coordinate_frame='camera',estimated_only=True,physical_reference_complete=False,**operation)
        if recovered:=data.get('automatic_seed_recovery'):
            result['seed_recovery']=dict(attempts=[{k:row[k] for k in (
                'seed_frame','phase_id','range','rgb_only','added','overlap_conflicts')} for row in recovered['attempts']],
                unresolved_intervals=recovered['unresolved_intervals'],preserved_pose_count=recovered['preserved_pose_count'],
                next_evidence=recovered.get('next_evidence',[])[:8],
                rgb_template_reviews=[dict(frame=row['frame'],status=row['status'],
                    candidate_count=len(row['hypotheses']),independent_mask_frames=row.get('independent_mask_frames',[]),
                    propagation_frames=[candidate.get('propagation_frames',[]) for candidate in row['hypotheses']])
                    for row in recovered.get('rgb_template_reviews',[])],
                review_frames=data.get('repair_review_frames',[]))
        if window:=data.get('short_window_preflight'):
            from agent_retarget.rgbd.object_recovery import short_window_recovery_advice

            result['short_window_preflight']=window
            result['short_window_next_evidence']=short_window_recovery_advice(window)
            if result['frames_with_pose']<result['frames']:
                result['next_step']=('For direction conflicts or unsupported spans, use prepare_rgb_object_window with '
                                     'the current asset, object track and reviewed phase. On a calibrated grid, retain this '
                                     'FP handle and receive its seed-review image. In fit_rgb_object_trajectory use '
                                     'fp_seed_handles, recurring material features and independent middle frames. '
                                     'Select finite support only if the source shows it throughout this window.')
        if window_image:=json.loads(receipt.read_text()).get('short_window_review'):
            file=path.parent/window_image['path']
            if digest(file)!=window_image['sha256']:
                raise ValueError('FoundationPose short-window image changed')
            image=dict(image_handle=f'{handle}_short_window',frame_index=data['seed_frame_index'],
                       image_sha256=window_image['sha256'],kind='fp_short_window_review')
            self.images.append(dict(path=str(file),record=image))
            result['short_window_image']=image
        if not recovery and (review:=data.get('seed_orientation_review')):
            file=path.parent/review['image']
            if digest(file)!=review['image_sha256']:
                raise ValueError('FP seed comparison image changed')
            image=dict(image_handle=f'{handle}_seed_review',frame_index=data['seed_frame_index'],
                       image_sha256=review['image_sha256'],kind='fp_same_frame_seed_review')
            self.images.append(dict(path=str(file),record=image))
            result['seed_orientation_review']=dict(state=review['state'],image=image,
                orientation_margin=review.get('distinct_orientation_gap'),
                initial_iou=(review.get('initial_fp') or {}).get('mask_iou'),
                selected_iou=(review.get('selected') or {}).get('mask_iou'),
                material_window_seed_handle=handle if camera_grid and review.get('initial_fp') else None)
            states=[(i,r['diagnostics'].get('rgb_tracking_review',{}).get('state'))
                    for i,r in enumerate(data['frames'])]
            result['seed_orientation_review']['first_rgb_continuity_loss'] = next(
                (i for i,state in states if state=='rgb_continuity_lost'),None)
        self._save()
        dump(folder/'RESULT.json',result)
        return result

    def _check_clock(self,data,receipt=None):
        expected=[f['source_time_s'] for f in self.data['frames']]
        if [f['source_time_s'] for f in data['frames']]!=expected or (receipt or data)['input_manifest_sha256']!=digest(self.metric_manifest()):
            raise ValueError('Perception source/clock changed; no truncation or filled missing frames')

    def estimate_depth(self,reason,phase_id=None):
        from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
        operation=self._operation_request(phase_id,'depth')
        if self.geometry:raise ToolFeedbackError('Keep the first completed geometry estimate; do not redraw it')
        if all(observations.depth_info(self.data,i) is not None and
               ('intrinsics' in f or 'intrinsics' in self.data['camera']) for i,f in enumerate(self.data['frames'])):
            return dict(reused_provided_geometry=True,provider_called=False,original_depth_unchanged=True,**operation)
        provider='da3' if 'da3' in self.providers else 'moge'
        folder=self._reserve(provider,dict(reason=reason,scope='Complete original source; estimate absent depth/calibration only',**operation))
        cfg=self.providers[provider]
        arguments=['--manifest',self.manifest,'--output',folder/'geometry','--source',cfg['source'],
                   '--checkpoint',cfg['checkpoint'],'--device',cfg['device']]
        if provider=='da3':
            if self.plan.get('calibrated_observation_binding'):
                binding=Path(self.plan['calibrated_observation_binding'])
                if self.plan['input_sha256'].get(str(binding))!=digest(binding):raise ValueError('Bind all measured camera inputs before joint depth')
                self.bindings[str(binding)]=digest(binding)
                module='agent_retarget.rgbd.calibrated_rgbd_workflow'
                arguments=['--manifest',self.manifest,'--binding',binding,'--output',folder/'geometry',
                    '--source',cfg['source'],'--checkpoint',cfg['checkpoint'],'--process-res',cfg['process_res']]
            else:
                module='agent_retarget.rgbd.da3_geometry'
                arguments+=['--process-res',cfg['process_res'],'--window-size',cfg['window_size']]
        else:
            module='agent_retarget.rgbd.monocular_geometry'
            arguments+=['--resolution-level',cfg['resolution_level'],
                        '--model-version',cfg.get('model_version',2),'--dependencies',cfg['dependencies']]
        self._run(provider,folder,module,arguments)
        metric=folder/'geometry/METRIC_INPUT.json';assert_same_rgb(self.manifest,metric)
        result=json.loads((folder/'geometry/GEOMETRY.json').read_text())
        if result.get('status')!='complete' or not result['full_source_coverage']:
            raise ValueError('Geometry provider did not finish the original source')
        self.geometry=dict(manifest=str(metric),depth_provider=result.get('provider'),
                           hashes={str(p):digest(p) for p in metric.parent.rglob('*') if p.is_file()})
        images=[]
        for path in sorted((metric.parent/'previews').glob('*.jpg')):
            index=int(path.stem);record=dict(image_handle=folder.name+'_'+path.stem,image_sha256=digest(path),
                frame_index=index,source_time_s=self.data['frames'][index]['source_time_s'],kind='attributed_depth_preview_not_GT')
            self.images.append(dict(path=str(path),record=record));images.append(record)
        self._save()
        summary=(json.loads(Path(result['consistency_summary']).read_text()) if result.get('consistency_summary') else None)
        return dict(frames=result['source_frames'],source_duration_s=result['source_duration_s'],
            depth_and_calibration='Missing inputs estimated by '+provider+'; supplied inputs preserved',
            camera_motion_estimated=False,world_extrinsic_estimated=False,physical_reference_complete=False,
            images=images,wall_s=result['wall_s'],multiview_quality=summary,**operation,
            next='Inspect the compact RGB-D consistency queue, then request actual RGB/depth only for unresolved windows. Pose-tracking jumps do not automatically mean bad depth.')

    def tools(self):
        reason=dict(type='string',minLength=1)
        phase_id=dict(type=['string','null'],minLength=1)
        def operation_schema(**fields):
            schema=obj(fields)
            schema['properties']['phase_id']=phase_id
            return schema
        tools=[Tool('perception_inventory','Read current hand/object/mask handles, exact asset-to-observed-instance identities, coverage and live selection. Initial context is a snapshot; call this when state changes. Does not invoke perception, infer identity, or consume a provider call.',self.inventory,obj({}),dict(type='object')),Tool('select_perception','Select immutable hand and object estimate handles for future inspections and new reference candidates. Existing prepared candidates and executions keep their original bindings. Selection is not a trajectory or physical certificate.',self.select,
            obj(dict(hand_handle=dict(type='string'),object_handle=dict(type='string'),reason=reason)),dict(type='object'))]
        tools.append(Tool('combine_object_tracks','Combine one independent pose track per declared object into a complete scene reference. Preserves every source timestamp and missing estimate. Requires all assets exactly once, distinct observed identities and the same camera/depth version. Does not merge bodies, fill poses or change earlier tracks.',self.combine_objects,
            obj(dict(object_handles=dict(type='array',minItems=1,uniqueItems=True,items=dict(type='string')),reason=reason)),dict(type='object')))
        if 'moge' in self.providers or 'da3' in self.providers:
            tools.append(Tool('estimate_depth','Run the frozen depth provider on the full original clock. Provide an optional reviewed phase_id to bind its question to the estimate. Existing depth is preserved.',self.estimate_depth,operation_schema(reason=reason),dict(type='object')))
        if 'da3' in self.providers and self.plan.get('calibrated_observation_binding'):
            tools.append(Tool('inspect_rgbd_consistency','Read the already-computed full-clock/all-camera RGB-D quality queue or at most eight detailed frames; no repeated inference. Empty frame_indices returns compact unresolved windows. Diagnostics are not contact acceptance.',self.inspect_rgbd_consistency,
                obj(dict(frame_indices=dict(type='array',maxItems=8,uniqueItems=True,items=dict(type='integer',minimum=0)))),dict(type='object')))
            tools.append(Tool('inspect_multiview_rgbd','Request paired original RGB and estimated depth for a synchronized frame and selected cameras. Fixed color scale, exact measured K/E, unknowns retained. Inspect actual images next round before correction.',self.inspect_multiview_rgbd,
                obj(dict(frame_index=dict(type='integer',minimum=0),camera_ids=dict(type='array',minItems=1,maxItems=4,items=dict(type='string')),question=reason)),dict(type='object')))
        if 'geocalib' in self.providers or self.plan.get('calibration_frame_convention'):
            tools.append(Tool('estimate_gravity','Resolve supplied measured calibration plus explicit coordinate convention first, without model calls. Only when that authority is absent, call the official GeoCalib provider; model scatter is not world calibration. No object trajectories or execution scores.',self.estimate_gravity,obj(dict(reason=reason)),dict(type='object')))
        if 'wilor' in self.providers:
            tools.append(Tool('estimate_hands','Run WiLoR over every original frame and keep missing detections explicit. Optional phase_id binds reviewed hand/approach evidence to the full-clock call.',self.estimate_hands,operation_schema(reason=reason),dict(type='object')))
        if 'sam' in self.providers:
            prompt_schema=obj(dict(object_handle=dict(type='string',pattern='^object_[0-9]+$'),frame_index=dict(type='integer',minimum=0,maximum=len(self.data['frames'])-1),
                box_xyxy=dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1)),reason=reason,
                point_prompts=dict(type=['array','null'],items=obj(dict(
                    xy=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1)),
                    label=dict(type='integer',enum=[0,1]))))))
            prompt_schema['required'].remove('point_prompts')
            prompt_schema['properties']['description']=dict(type=['string','null'],minLength=1)
            prompt_schema['properties']['phase_id']=phase_id
            tools.append(Tool('segment_object','Run existing SAM on an actually attached source RGB frame using a normalized box and optional positive/negative points. A missing instance can be registered with an unused object_N handle and an explicit visual description; existing identities cannot be reassigned. Inspect the returned mask overlay, then track_object with its matching declared asset. Original observations and prior estimates remain unchanged.',self.segment_object,
                prompt_schema,dict(type='object')))
        if 'foundationpose' in self.providers:
            track_schema=operation_schema(mask_handle=dict(type='string'),asset_handle=dict(type='string'),reason=reason)
            track_schema['properties']['hand_handle']=dict(type=['string','null'],minLength=1)
            track_schema['properties']['depth_reliable']=dict(type=['boolean','null'])
            tools.append(Tool('track_object','Track the current object from a reviewed seed. Prelude classifies failures, checks other visible frames by source node, and fills only supported gaps, using SAM3D alignment when configured and RGB when depth fails. Review short_window_image and repair_review_frames. For unresolved intervals request the next visible source evidence or fit bounded RGB material landmarks.',self.track_object,
                track_schema,dict(type='object')))
            tools.append(Tool('repair_object_window','Splice a bounded interval from another observed seed or an RGB material-landmark proposal for the same asset. Keep every outside pose intact. Inspect the reported seam frames before handoff.',self.repair_object_window,
                obj(dict(parent_handle=dict(type='string'),replacement_handle=dict(type='string'),start_frame=dict(type='integer',minimum=0),
                         end_frame=dict(type='integer',minimum=0),reason=reason)),dict(type='object')))
        if self.plan.get('perception_cache'):
            from .perception_history import PerceptionHistory
            tools.append(PerceptionHistory(self._load_cache(self.plan['perception_cache'])).tool())
        return tools
