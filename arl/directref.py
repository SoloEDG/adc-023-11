"""Direct whole-episode retention reference.

This is the memory baseline described by the task: for the entire training
batch it retains every episode's forward activations (states and incoming
hidden chains), log-probabilities, values, V-trace weights and constructed
targets/advantages before running any reverse pass.  Its numerical outputs are
the same training semantics as :func:`arl.learner.update` and
:func:`arl.longtrain.long_update`; it exists to give an identical-output
oracle and an honest staging-memory comparison.
"""
import math

from .model import Policy
from .fragments import replay
from .correction import weights
from .targets import construct
from .learner import TrainState
from .longtrain import BatchReport, EpisodeOutcome


def direct_retain_update(state, fragments, lr=0.01, beta=0.9):
    if not fragments:
        raise ValueError('invalid update')
    if not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    policy = state.policy
    for fragment in fragments:
        if fragment.version > policy.version:
            raise ValueError('future behavior version')

    # Phase A: retain the full per-episode working set for the whole batch.
    retained = []
    for fragment in fragments:
        hs, prev, logp, values, bootstrap = replay(policy, fragment)
        behavior_logp = tuple(row.behavior_logp for row in fragment.rows)
        rho, trace = weights(logp, behavior_logp)
        targets, advantages = construct(
            fragment.rows, values, bootstrap, rho, trace)
        retained.append({
            'fragment': fragment, 'hs': hs, 'prev': prev, 'logp': logp,
            'values': values, 'targets': targets, 'advantages': advantages,
        })

    # Phase B: reverse all episodes while the complete retained set is alive.
    outcomes = []
    wx, wh, b, wp, bp, wv, bv = policy.theta
    for item in retained:
        fragment = item['fragment']
        rows = fragment.rows
        hs, prev = item['hs'], item['prev']
        logp, values = item['logp'], item['values']
        targets, advantages = item['targets'], item['advantages']
        length = len(rows)
        g = [0.0] * 7
        carry = 0.0
        for i in range(length - 1, -1, -1):
            row = rows[i]
            h = hs[i]
            p = policy.forward(row.observation, prev[i])[1]
            dz = (p - row.action) * advantages[i]
            dv = values[i] - targets[i]
            g[3] += dz * h
            g[4] += dz
            g[5] += dv * h
            g[6] += dv
            dh = dz * wp + dv * wv + carry
            da = dh * (1.0 - h * h)
            g[0] += da * row.observation
            g[1] += da * prev[i]
            g[2] += da
            carry = da * wh
        loss = math.fsum(
            -lp * a + 0.5 * (v - y) ** 2
            for lp, a, v, y in zip(logp, advantages, values, targets)
        ) / length
        outcomes.append(EpisodeOutcome(
            loss=loss, gradient=tuple(v / length for v in g), count=length,
            identity=fragment.identity, version=fragment.version))

    total_steps = sum(o.count for o in outcomes)
    gradient = tuple(
        math.fsum(o.gradient[j] * o.count for o in outcomes) / total_steps
        for j in range(7))
    momentum = tuple(beta * m + g for m, g in zip(state.momentum, gradient))
    theta = tuple(w - lr * m for w, m in zip(policy.theta, momentum))
    new_state = TrainState(
        Policy(policy.version + 1, theta), momentum, state.step + 1)
    report = BatchReport(
        step=new_state.step, version=new_state.policy.version,
        losses=tuple(o.loss for o in outcomes), gradient=gradient,
        momentum=momentum, theta=theta,
        counts=tuple(o.count for o in outcomes),
        identities=tuple(f.identity for f in fragments),
        behavior_versions=tuple(f.version for f in fragments),
        episodes=tuple(outcomes))
    return new_state, report
