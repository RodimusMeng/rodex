"""Scope the existing node GPU lease to a compute stage, not model deliberation."""
from contextlib import contextmanager
import csv
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys
import time

from .node_gpu_pool import NodeGpuPool
from .visual_evidence import write


CUDA_BUS_PROBE = """import ctypes, sys
driver = ctypes.CDLL('libcuda.so.1')
count, device = ctypes.c_int(), ctypes.c_int()
bus = ctypes.create_string_buffer(32)
if (driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetPCIBusId(bus, len(bus), device)):
    sys.exit(2)
print(bus.value.decode())
"""


def _bus_key(value):
    import re

    fields=re.fullmatch(r'([a-fA-F0-9]+):([a-fA-F0-9]{2}):([a-fA-F0-9]{2})\.([0-7])',value.strip())
    if fields is None:
        raise ValueError('Expected an exact GPU PCI address')
    return tuple(int(x,16) for x in fields.groups())


@lru_cache(maxsize=64)
def _cuda_selector(python, uuid, first, libraries):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,pci.bus_id',
        '--format=csv,noheader'],text=True,timeout=15).splitlines()
    devices=sorted((_bus_key(bus),identity) for identity,bus in (row.split(', ',1) for row in rows))
    matches=[(i,bus) for i,(bus,identity) in enumerate(devices) if identity==uuid]
    if len(matches)!=1:
        raise ValueError('The leased UUID has no unique local PCI address')
    ordinal,bus=matches[0]
    for selector in dict.fromkeys((first,str(ordinal))):
        env={'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':selector}
        if libraries:
            env['LD_LIBRARY_PATH']=libraries
        result=subprocess.run([python,'-c',CUDA_BUS_PROBE],env=env,
                              capture_output=True,text=True,timeout=20)
        if result.returncode==0 and _bus_key(result.stdout)==bus:
            return selector
    raise ValueError('Configured interpreter cannot address its leased PCI device')


def pin_visible_device(python, environment):
    from agent_retarget.rua.program import InfrastructureToolError

    uuid=environment['DEX_RGBD_GPU_LEASE']
    first=environment.get('CUDA_VISIBLE_DEVICES') or uuid
    try:
        selected=_cuda_selector(python,uuid,first,environment.get('LD_LIBRARY_PATH'))
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        raise InfrastructureToolError('The leased GPU is not visible to this provider; check the host CUDA/PCI mapping') from exc
    environment.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=selected)
    return dict(gpu_uuid=uuid,cuda_selector=selected,cuda_pci_identity_verified=True)


# Verified whole-process peak is 6902 MiB, including the CUDA context.
# Leave more than 3 GiB for provider variation and shared-host allocations.
SAM_SINGLE_IMAGE_FREE_MIB = 10240


class GpuAdmissionDeferred(TimeoutError):
    def __init__(self, wait_s):
        super().__init__('GPU capacity did not become available within the tool wait window')
        self.wait_s = wait_s


def single_image_candidates(rows):
    devices = [(int(memory), int(index), uuid.strip())
               for index, uuid, memory in csv.reader(rows.splitlines())
               if int(memory) >= SAM_SINGLE_IMAGE_FREE_MIB]
    return [(index, uuid) for _, index, uuid in sorted(devices, reverse=True)]


def make_pool(work, *, qualified_single_image=False):
    sys.path.insert(0, str(work))
    from gpu_resources import GpuPool
    class StagePool(GpuPool):
        def candidates(self):
            if not qualified_single_image:
                return super().candidates()
            rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                '--format=csv,noheader,nounits'], text=True, timeout=15)
            return single_image_candidates(rows)

        def policy(self):
            result = super().policy()
            result['max_concurrent_jobs'] = 8
            result['minimum_free_memory_mb'] = max(result['minimum_free_memory_mb'], 49152)
            if result['mode'] == 'shared':
                result['maximum_device_utilization_percent'] = 100
            if qualified_single_image:
                result['single_image_sam_alternative'] = dict(
                    minimum_free_memory_mb=SAM_SINGLE_IMAGE_FREE_MIB, maximum_device_utilization_percent=100)
            return result
    root=Path(os.environ.get('DEX_GPU_LEASE_ROOT',str(work/'gpu_auxiliary_leases')))
    return NodeGpuPool(StagePool(root))


@contextmanager
def stage_gpu(record, label, *, pool=None, wait_timeout_s=None):
    if os.environ.get('DEX_RGBD_GPU_LEASE'):
        yield
        return
    work = Path(os.environ['DEX_STAGE_GPU_WORK']).resolve()
    pool = pool or make_pool(work,qualified_single_image=(label=="perception/sam_single_image"))
    started = time.monotonic()
    write(record, dict(state='waiting_for_shared_lease', label=label))
    lease = None
    while lease is None:
        lease = pool.try_acquire(label)
        if lease is None:
            elapsed = time.monotonic() - started
            if wait_timeout_s is not None and elapsed >= wait_timeout_s:
                write(record, dict(state='deferred_no_gpu', label=label, queue_wait_s=elapsed))
                raise GpuAdmissionDeferred(elapsed)
            poll_s = 2 if label == 'perception/sam_single_image' else 5
            time.sleep(poll_s if wait_timeout_s is None else min(poll_s, wait_timeout_s - elapsed))
    acquired = time.monotonic()
    changes = dict(CUDA_VISIBLE_DEVICES=lease.uuid, DEX_RGBD_GPU_LEASE=lease.uuid,
        MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID=str(lease.index),
        DEX_RUA_RENDER_EGL_DEVICE_ID=str(lease.index))
    original = {key: os.environ.get(key) for key in changes}
    try:
        os.environ.update(changes)
        write(record, dict(state='running', label=label, gpu_uuid=lease.uuid,
                          queue_wait_s=acquired-started))
        yield
    finally:
        for key, value in original.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
        lease.close()
        write(record, dict(state='released', label=label, gpu_uuid=lease.uuid,
                          queue_wait_s=acquired-started,
                          elapsed_including_wait_s=time.monotonic()-started))
