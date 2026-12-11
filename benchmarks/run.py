"""Predeclared protocol: warm once; five times; separate tracked peak run."""
import json
import platform
import statistics
import time
import tracemalloc
from arl.sampling import Actor
from arl.model import Policy
from arl.learner import TrainState, update


def workload(actors=32,fragments=16,length=8):
    p=Policy()
    result=[]
    for i in range(actors):
        a=Actor(i)
        for _ in range(fragments):result.append(a.sample(p,length))
    return tuple(result)


def main():
    fs=workload();state=TrainState();update(state,fs)
    times=[]
    for _ in range(5):
        start=time.perf_counter();out=update(state,fs);times.append(time.perf_counter()-start)
    tracemalloc.start();out=update(state,fs);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    print(json.dumps({'environment':platform.platform(),'python':platform.python_version(),
        'seed':23,'actors':32,'fragments_per_actor':16,'max_length':8,'fragments':len(fs),
        'transitions':sum(len(f.rows) for f in fs),'seconds':times,
        'median_seconds':statistics.median(times),'traced_peak_bytes':peak,
        'tracked_current_bytes':current,'scope':'learner update only, inputs prebuilt, outputs retained; allocation peak separate from timing',
        'theta':out[0].policy.theta},indent=2))

if __name__=='__main__':main()
