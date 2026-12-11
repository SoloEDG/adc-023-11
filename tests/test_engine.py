import dataclasses
import math
import os
import unittest
from arl.model import Policy
from arl.sampling import Actor
from arl.fragments import Fragment, Transition, replay
from arl.correction import weights
from arl.targets import construct
from arl.learner import TrainState, evaluate, frozen_loss, update
from arl.publication import Publisher
from arl.cli import run

class Numeric(unittest.TestCase):
    def test_gradient(self):
        p=Policy(); f=Actor(0).sample(p,8);r=evaluate(p,f)
        for j,g in enumerate(r.gradient):
            a=list(p.theta);b=list(p.theta);a[j]+=1e-6;b[j]-=1e-6
            numerical=(frozen_loss(Policy(0,tuple(a)),f,r.targets,r.advantages)-frozen_loss(Policy(0,tuple(b)),f,r.targets,r.advantages))/2e-6
            self.assertAlmostEqual(g,numerical,places=7)

    def test_trace_identity(self):
        # On-policy rho=c=1 collapses V-trace to discounted observed returns.
        p=Policy();f=Actor(1).sample(p,8)
        _,_,lp,values,boot=replay(p,f)
        y,a=construct(f.rows,values,boot,*weights(lp,lp))
        g=boot;reference=[]
        for row in reversed(f.rows):
            g=row.reward+(0 if row.terminated else .97*g)
            reference.append(g)
        for x,z in zip(y,reversed(reference)):self.assertAlmostEqual(x,z,places=12)

    def test_terminal(self):
        row=Transition(1,1,2,100,True,False,-.5)
        self.assertEqual(construct((row,),(10,),100,(1,),(1,))[0],(2,))

    def test_truncation_contract(self):
        row=Transition(1,1,2,100,False,True,-.5)
        self.assertAlmostEqual(construct((row,),(10,),100,(1,),(1,))[0][0],99)

    def test_permutation(self):
        s=TrainState();fs=[Actor(i).sample(s.policy,5+i) for i in range(4)]
        a,_=update(s,fs);b,_=update(s,list(reversed(fs)))
        self.assertEqual(a,b)

    def test_immutable_and_future(self):
        s=TrainState();f=Actor(0).sample(Policy(2),3)
        with self.assertRaises(ValueError):update(s,[f])
        self.assertEqual(s.step,0)

    def test_actor_continuation(self):
        a=Actor(0);b=Actor(0);p=Policy()
        x=a.sample(p,3);z=a.sample(p,3);whole=b.sample(p,6)
        self.assertEqual(x.rows+z.rows,whole.rows)
        self.assertEqual(z.hidden,replay(p,x)[0][-1])

    def test_behavior_logp(self):
        p=Policy(3);f=Actor(2).sample(p,8)
        _,_,lp,_,_=replay(p,f)
        self.assertEqual(lp,tuple(r.behavior_logp for r in f.rows))

    def test_publication(self):
        pub=Publisher(Policy());before=pub.snapshot()
        with self.assertRaises(ValueError):pub.publish(Policy())
        pub.publish(Policy(1));self.assertEqual(before.version,0)

    def test_bad_fragment(self):
        r=Transition(1,0,1,-1,True,False,-1)
        with self.assertRaises(ValueError):Fragment(0,0,0,0,0,(r,r))

    def test_finite_large_logits(self):
        p=Policy(0,(1,.5,0,1000,0,1,0))
        self.assertTrue(math.isfinite(p.logp(1,0,0)[1]))

    def test_empty_update(self):
        with self.assertRaises(ValueError):update(TrainState(),[])

class Processes(unittest.TestCase):
    def test_end_to_end(self):
        a=run();b=run()
        self.assertEqual(len(a['sampler_pids']),2)
        self.assertNotIn(os.getpid(),a['sampler_pids'])
        self.assertEqual(a['theta'],b['theta'])
        self.assertEqual(a['reports'],b['reports'])
        self.assertTrue(any(r['version']-min(r['behavior_versions'])>1 for r in a['reports']))

if __name__=='__main__':unittest.main()
