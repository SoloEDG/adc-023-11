"""Memory-efficient full-episode recurrent training with time-sliced reverse.

The stock :mod:`arl.learner` path keeps one full replay's activations per
fragment and the batch-wide ``Result`` targets/advantages.  For a batch of
64 episodes of 256/4096 steps the retained working set grows with every valid
step even though the model has only seven parameters.

This module keeps the exact same training semantics as
:func:`arl.learner.update`:

* every complete episode is replayed from its entry hidden state (zero for a
  fresh episode) -- nothing is split into independent gradient segments;
* the forward recurrent chain is recorded only through chunk-boundary
  checkpoints; the reverse pass replays each chunk on demand and carries the
  recurrent gradient ``carry`` and the V-trace backward recurrence
  (``next_target``/``next_value``) across chunk boundaries, so the dependency
  chain is global over the whole episode;
* targets/advantages/loss terms are fused into the descending reverse pass and
  are never retained for the whole batch;
* the caller receives only per-episode losses, the total normalized gradient,
  the new parameters and momentum; step-level attribution at requested
  positions is available through :meth:`LongLearner.spot_check`, which pays
  for a recomputation (always included in timing/memory measurements).

Numerical expressions and summation order mirror ``arl.learner`` so outputs
agree to floating-point roundoff.
"""
from dataclasses import dataclass
import math

from .model import Policy
from .fragments import replay
from .learner import TrainState


@dataclass(frozen=True)
class EpisodeOutcome:
    """Compact per-episode output (no stepwise intermediates)."""
    loss: float
    gradient: tuple          # mean per-step raw gradient, length 7
    count: int
    identity: tuple
    version: int


@dataclass(frozen=True)
class BatchReport:
    """Everything the caller needs after one complete batch update."""
    step: int
    version: int
    losses: tuple            # one loss per episode, fragment order
    gradient: tuple           # total gradient normalized by all valid steps
    momentum: tuple
    theta: tuple
    counts: tuple
    identities: tuple
    behavior_versions: tuple
    episodes: tuple


def _sigmoid_from_h(z):
    """Stable Bernoulli probability, same branch form as ``Policy.forward``."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def stream_episode(policy, fragment, chunk_size=256, gamma=0.97,
                   rho_cap=1.0, trace_cap=1.0, probe_positions=()):
    """Run one full episode through the checkpointed fused reverse.

    Returns ``(EpisodeOutcome, probes)`` where ``probes`` maps each requested
    position to its target/behavior-probability attribution (recomputed in
    this same pass).  The global recurrent and V-trace carries cross chunk
    boundaries; chunks are only a memory scheduling device.
    """
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    if not 0 <= gamma <= 1 or min(rho_cap, trace_cap) <= 0:
        raise ValueError('invalid training inputs')
    rows = fragment.rows
    length = len(rows)
    wx, wh, b, wp, bp, wv, bv = policy.theta
    behavior_logp = tuple(row.behavior_logp for row in rows)
    wanted = set(probe_positions)
    probes = {}

    # Phase 1: one continuous record forward from the episode entry state.
    # Only chunk-entry hidden checkpoints survive; per-step activations do not.
    checkpoints = [fragment.hidden]
    h = fragment.hidden
    for t, row in enumerate(rows):
        h, _, _ = policy.logp(row.observation, h, row.action)
        if (t + 1) % chunk_size == 0 and t + 1 < length:
            checkpoints.append(h)
    bootstrap = policy.forward(rows[-1].next_observation, h)[2]

    gradient = [0.0] * 7
    carry = 0.0                 # dL / d(hidden entering current step)
    next_target = bootstrap     # V-trace backward target recurrence
    next_value = bootstrap      # values[t+1], bootstrap past the last step
    terms = [0.0] * length       # forward-order loss terms for exact fsum

    n_chunks = (length + chunk_size - 1) // chunk_size
    for chunk in range(n_chunks - 1, -1, -1):
        start = chunk * chunk_size
        end = min(length, start + chunk_size)
        checkpoint = checkpoints[chunk]

        # Recompute this chunk's forward activations from its boundary state.
        hs = []
        logps = []
        values = []
        hh = checkpoint
        for t in range(start, end):
            ho, lp, v = policy.logp(rows[t].observation, hh, rows[t].action)
            hs.append(ho)
            logps.append(lp)
            values.append(v)
            hh = ho

        # Fused descending pass: V-trace targets, weights, loss terms and the
        # analytic recurrent reverse all share one traversal.
        for idx in range(end - start - 1, -1, -1):
            t = start + idx
            row = rows[t]
            h_t = hs[idx]
            lp_t = logps[idx]
            v_t = values[idx]
            h_in = checkpoint if idx == 0 else hs[idx - 1]

            p_t = _sigmoid_from_h(wp * h_t + bp)
            ratio = math.exp(lp_t - behavior_logp[t])
            rho = min(rho_cap, ratio)
            trace = min(trace_cap, ratio)

            discount = 0.0 if row.terminated else gamma
            delta = rho * (row.reward + discount * next_value - v_t)
            target = v_t + delta + discount * trace * (next_target - next_value)
            advantage = rho * (row.reward + discount * next_target - v_t)

            terms[t] = -lp_t * advantage + 0.5 * (v_t - target) ** 2

            dz = (p_t - row.action) * advantage
            dv = v_t - target
            gradient[3] += dz * h_t
            gradient[4] += dz
            gradient[5] += dv * h_t
            gradient[6] += dv
            dh = dz * wp + dv * wv + carry
            da = dh * (1.0 - h_t * h_t)
            gradient[0] += da * row.observation
            gradient[1] += da * h_in
            gradient[2] += da
            carry = da * wh

            if t in wanted:
                probes[t] = {
                    'position': t,
                    'observation': row.observation,
                    'action': row.action,
                    'behavior_logp': behavior_logp[t],
                    'behavior_prob': math.exp(behavior_logp[t]),
                    'target_logp': lp_t,
                    'target_action_prob': p_t,
                    'target_prob': math.exp(lp_t),
                    'rho': rho,
                    'trace': trace,
                    'reward': row.reward,
                    'terminated': row.terminated,
                    'truncated': row.truncated,
                    'value': v_t,
                    'target': target,
                    'advantage': advantage,
                    'hidden_in': h_in,
                    'hidden_out': h_t,
                }

            next_target = target
            next_value = v_t

    loss = math.fsum(terms) / length
    episode_gradient = tuple(v / length for v in gradient)
    outcome = EpisodeOutcome(
        loss=loss, gradient=episode_gradient, count=length,
        identity=fragment.identity, version=fragment.version)
    return outcome, probes


def long_update(state, fragments, lr=0.01, beta=0.9, chunk_size=256,
                gamma=0.97, rho_cap=1.0, trace_cap=1.0):
    """Pure functional full-batch update; never mutates ``state``.

    All per-episode work is accumulated in locals; the new :class:`TrainState`
    is constructed only after every episode succeeds, so a raised error leaves
    the caller's state (including momentum) untouched.
    """
    if not fragments:
        raise ValueError('invalid update')
    if not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    policy = state.policy
    # Same contract check as arl.learner.evaluate, upfront for the whole batch.
    for fragment in fragments:
        if fragment.version > policy.version:
            raise ValueError('future behavior version')

    outcomes = []
    for fragment in fragments:
        outcome, _ = stream_episode(
            policy, fragment, chunk_size=chunk_size, gamma=gamma,
            rho_cap=rho_cap, trace_cap=trace_cap)
        outcomes.append(outcome)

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


class LongLearner:
    """Stateful owner with atomic commit and on-demand position attribution."""

    def __init__(self, state=None, chunk_size=256, gamma=0.97,
                 rho_cap=1.0, trace_cap=1.0):
        self._state = state if state is not None else TrainState()
        self.chunk_size = chunk_size
        self.gamma = gamma
        self.rho_cap = rho_cap
        self.trace_cap = trace_cap

    @property
    def state(self):
        return self._state

    def update(self, fragments, lr=0.01, beta=0.9):
        """Run one batch; commit momentum/params only after full success."""
        new_state, report = long_update(
            self._state, fragments, lr=lr, beta=beta,
            chunk_size=self.chunk_size, gamma=self.gamma,
            rho_cap=self.rho_cap, trace_cap=self.trace_cap)
        self._state = new_state
        return report

    def spot_check(self, fragment, positions, policy=None):
        """Recompute and return target/behavior-probability attribution.

        The recomputation runs the production chunked recurrence (including
        every replay); callers timing this call must count the whole cost.
        """
        chosen = policy if policy is not None else self._state.policy
        if fragment.version > chosen.version:
            raise ValueError('future behavior version')
        _, probes = stream_episode(
            chosen, fragment, chunk_size=self.chunk_size, gamma=self.gamma,
            rho_cap=self.rho_cap, trace_cap=self.trace_cap,
            probe_positions=tuple(positions))
        return [probes[t] for t in positions]


def direct_spot_check(policy, fragment, positions):
    """Independent direct-reference attribution via the stock replay/targets."""
    from .correction import weights
    from .targets import construct
    rows = fragment.rows
    hs, prev, logp, values, bootstrap = replay(policy, fragment)
    rho, trace = weights(logp, tuple(r.behavior_logp for r in rows))
    targets, advantages = construct(rows, values, bootstrap, rho, trace)
    out = []
    for t in positions:
        row = rows[t]
        out.append({
            'position': t,
            'behavior_logp': row.behavior_logp,
            'behavior_prob': math.exp(row.behavior_logp),
            'target_logp': logp[t],
            'target_prob': math.exp(logp[t]),
            'rho': rho[t], 'trace': trace[t],
            'value': values[t], 'target': targets[t],
            'advantage': advantages[t],
            'hidden_out': hs[t], 'hidden_in': prev[t],
        })
    return out
