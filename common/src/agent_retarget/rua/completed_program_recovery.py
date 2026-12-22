"""Reopen a completed program before registration without invoking it again."""
from pathlib import Path
import json
from agent_retarget.common import verified_digest
from .program import _check_inputs


def read_completed_program(folder,proposal):
    folder=Path(folder)
    result=json.loads((folder/'RESULT.json').read_bytes())
    keys={'program.py':'program_sha256','CONTEXT.json':'context_sha256',
          'TOOLS.json':'tools_sha256','OUTPUT_CONTRACT.json':'output_contract_sha256',
          'EXECUTION_POLICY.json':'execution_policy_sha256'}
    expected={name:result[field] for name,field in keys.items()}
    if ((folder/'program.py').read_text()!=proposal['program']
            or not result.get('artifact_integrity',{}).get('verified')
            or not _check_inputs(folder,expected)['verified']):
        raise ValueError('The completed program does not match its original decision or sealed input.')
    trace=json.loads((folder/'TOOL_TRACE.json').read_bytes())
    if trace!=result['tool_calls']:
        raise ValueError('Completed program tool evidence changed.')
    if str(result.get('error','')).startswith(('InfrastructureToolError','ProgramArtifactError')):
        raise ValueError('The program did not produce a sealed executable outcome.')
    return result
