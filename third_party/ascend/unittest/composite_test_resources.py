"""Keep device timing uncontended without invoking npu-smi."""
import ctypes,json,os,time
from pathlib import Path

def wait_exclusive(label,output):
    library=ctypes.CDLL('/usr/local/Ascend/driver/lib64/driver/libdcmi.so')
    if library.dcmiv2_init()!=0:raise RuntimeError('Device resource API initialization failed')
    class Process(ctypes.Structure):
        _fields_=[('pid',ctypes.c_int),('memory',ctypes.c_ulong)]
    device=int(os.environ.get('ASCEND_RT_VISIBLE_DEVICES','0').split(',')[0])
    output=Path(output);output.mkdir(parents=True,exist_ok=True);quiet=None
    while True:
        processes=(Process*4096)();count=ctypes.c_int(4096)
        rc=library.dcmiv2_get_device_proc_mem_info(device,processes,ctypes.byref(count))
        if rc or not 0<=count.value<=4096:raise RuntimeError('Device resource API read failed')
        foreign=sorted({p.pid for p in processes[:count.value] if p.pid>0 and p.pid!=os.getpid()})
        now=time.monotonic()
        if foreign:quiet=None
        elif quiet is None:quiet=now
        remaining=30 if quiet is None else max(0,30-(now-quiet))
        state=dict(label=label,device=device,foreign_pids=foreign,quiet_seconds_remaining=remaining,worker_pid=os.getpid())
        (output/'resource-wait.json').write_text(json.dumps(state,indent=2))
        print('WAIT_RESOURCE '+json.dumps(state),flush=True)
        if not foreign and remaining==0:return
        time.sleep(15 if foreign else min(5,remaining))
