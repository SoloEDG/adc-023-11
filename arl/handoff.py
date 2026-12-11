"""Real spawn processes, bounded payload queue, timed fail-stop cleanup."""
import multiprocessing as mp
import queue
import time
import os
import traceback
from .sampling import Actor

def worker(actor_id, count, length, commands, results):
    try:
        actor=Actor(actor_id)
        for _ in range(count):
            policy=commands.get(timeout=20)
            fragment=actor.sample(policy,length)
            results.put(('fragment',os.getpid(),fragment),timeout=20)
    except BaseException:
        try:results.put(('error',os.getpid(),traceback.format_exc()),timeout=1)
        except queue.Full:pass

class Samplers:
    def __init__(self, actors=2, rounds=4, length=8, capacity=2, timeout=20):
        if min(actors,rounds,length,capacity)<=0:raise ValueError('positive sizes required')
        self.ctx=mp.get_context('spawn')
        self.output=self.ctx.Queue(maxsize=capacity)
        self.commands=[self.ctx.Queue(maxsize=1) for _ in range(actors)]
        self.processes=[self.ctx.Process(target=worker,args=(i,rounds,length,c,self.output)) for i,c in enumerate(self.commands)]
        self.rounds=rounds;self.timeout=timeout;self.pids=set()
        self.by_pid={}

    def __enter__(self):
        for p in self.processes:p.start()
        self.by_pid={p.pid:i for i,p in enumerate(self.processes)}
        return self

    def dispatch(self, policy):
        for c in self.commands:c.put(policy,timeout=self.timeout)

    def receive(self):
        deadline=time.monotonic()+self.timeout
        while time.monotonic()<deadline:
            try:
                kind,pid,payload=self.output.get(timeout=min(0.2,max(0.001,deadline-time.monotonic())))
                if kind=='error':raise RuntimeError(payload)
                self.pids.add(pid)
                return payload
            except queue.Empty:
                if any(p.exitcode not in (None,0) for p in self.processes):
                    raise RuntimeError('sampler failed')
        raise TimeoutError('trajectory handoff timed out')

    def __exit__(self,*exc):
        for p in self.processes:p.join(timeout=1)
        for p in self.processes:
            if p.is_alive():p.terminate();p.join(timeout=2)
        for q in [self.output]+self.commands:
            q.cancel_join_thread();q.close()
