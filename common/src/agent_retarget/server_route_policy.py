"""Enforce host-owned, server-local routes for managed inference profiles."""
from pathlib import Path
import json
from urllib.parse import urlsplit


def validate(directory, settings):
    directory=Path(directory).resolve()
    policy_path=directory.parent/'SERVER_EXECUTION_POLICY.json'
    if not policy_path.exists():
        return None
    policy=json.loads(policy_path.read_text())
    if policy.get('schema')!='dex-server-execution-policy-v1':
        raise ValueError('Unrecognized server execution policy')
    target=policy.get('profiles',{}).get(directory.name)
    if target is None:
        raise ValueError('Managed inference profile has no server route')
    proxy=settings.get('proxy_url')
    if (proxy!=target['proxy_url'] or settings.get('proxy_required') is not True
            or settings.get('execution_route_kind')!='server_local_nvidia_only_proxy'):
        raise ValueError('Managed inference requires its server-local proxy; laptop tunnels and direct fallback are disabled')
    parsed=urlsplit(proxy)
    if parsed.scheme!='http' or parsed.hostname!='localhost' or parsed.port in (17891,17892,17893):
        raise ValueError('Inference cannot depend on a laptop reverse tunnel')
    qualification=Path(settings.get('server_route_qualification','')).resolve()
    if str(qualification)!=target['qualification']:
        raise ValueError('Server route qualification changed')
    proof=json.loads(qualification.read_text())
    if (proof.get('laptop_or_reverse_ssh_required') is not False
            or proof.get('network_ready') is not True
            or proof.get('proxy')!=parsed.netloc):
        raise ValueError('Server route is not independently qualified')
    if not Path('/proc/self').is_dir():
        raise ValueError('Managed scientific inference must execute on its server')
    return dict(server_only=True,proxy_url=proxy,qualification=str(qualification),
                live_model_availability_asserted=False)
