import json
import time
from .learner import TrainState,update
from .publication import Publisher
from .handoff import Samplers

def run(actors=2,rounds=4,length=8):
    state=TrainState();publication=Publisher(state.policy)
    reports=[];start=time.perf_counter()
    with Samplers(actors,rounds,length) as sampling:
        for r in range(rounds):
            # Alternating old/new snapshots exercises genuine behavior lag.
            chosen=publication.snapshot() if r%2==0 else old
            old=publication.snapshot()
            sampling.dispatch(chosen)
            batch=[sampling.receive() for _ in range(actors)]
            batch.sort(key=lambda f:f.identity)
            state,results=update(state,batch)
            publication.publish(state.policy)
            reports.append({'step':state.step,'version':state.policy.version,
                'behavior_versions':[f.version for f in batch],
                'identities':[f.identity for f in batch],
                'transitions':sum(r.count for r in results),'loss':[r.loss for r in results]})
        pids=sorted(sampling.pids)
    return {'sampler_pids':pids,'reports':reports,'theta':state.policy.theta,
            'momentum':state.momentum,'seconds':time.perf_counter()-start}

if __name__=='__main__':print(json.dumps(run(),indent=2))
