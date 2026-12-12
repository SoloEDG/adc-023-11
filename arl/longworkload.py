"""Deterministic seed-31 long-trajectory workload for the optimization gate.

Builds, for each requested length (256 and 4096), 64 complete episodes of
exactly that many transitions.  The batch exercises:

* policy lag 0..8: an eight-round chain of real learner updates on seed-31
  short episodes produces policies version 0..8 (with momentum); episode i is
  pinned to the stale chain policy ``version = 8 - lag`` and its behavior
  log-probabilities are sampled under that policy's own recurrent chain;
* both endings: half the episodes end in a genuine terminal transition
  (discount zero at the boundary), half hit the exact time horizon and are
  truncated (with the collector's post-reset boundary observation);
* every lag group is represented and every episode has ``length`` rows, so no
  high-lag fragment can be silently dropped.

Inputs are plain public ``Fragment``/``Transition`` objects; generation uses
the real :class:`arl.environment.Process` and :class:`arl.model.Policy`.
"""
import random

from .model import Policy
from .environment import Process
from .fragments import Fragment, Transition
from .learner import TrainState, update as stock_update


LAG_MAX = 8
LAG_CHAIN_ROUNDS = 8
EPISODES = 64
SEED = 31


def build_lag_chain(seed=SEED, rounds=LAG_CHAIN_ROUNDS):
    """Run ``rounds`` real stock updates on seed-derived short episodes.

    Returns ``(state, policies)`` where ``policies[k]`` is the pinned policy
    of version ``k`` (``policies[0]`` is the initial policy).  The final
    state carries the momentum the long-batch update must continue.
    """
    state = TrainState()
    policies = [state.policy]
    for r in range(rounds):
        batch = []
        for actor in range(8):
            # Fresh deterministic short trajectories per chain round.
            proc_seed = seed + r * 1009 + actor * 37
            rng = random.Random(proc_seed + 5000)
            proc = Process(proc_seed, horizon=48, termination_prob=0.05)
            obs = proc.reset()
            hidden = 0.0
            rows = []
            for _ in range(48):
                h_out, p, _ = state.policy.forward(obs, hidden)
                action = int(rng.random() < p)
                _, logp, _ = state.policy.logp(obs, hidden, action)
                nxt, reward, terminal, truncated = proc.step(action)
                delivered = proc.reset() if (terminal or truncated) else nxt
                rows.append(Transition(
                    obs, action, reward, delivered, terminal, truncated, logp))
                obs, hidden = delivered, h_out
                if terminal or truncated:
                    break
            batch.append(Fragment(
                actor=actor, episode=r, start=0, version=state.policy.version,
                hidden=0.0, rows=tuple(rows)))
        state, _ = stock_update(state, tuple(batch))
        policies.append(state.policy)
    return state, tuple(policies)


def _sample_long_episode(episode_index, length, policy, ending, seed):
    """Sample one exact-``length`` episode under a pinned behavior policy."""
    proc_seed = seed * 100003 + episode_index * 977 + length
    action_rng = random.Random(seed * 7919 + episode_index * 131 + length)
    # Zero autonomous termination inside the long horizon; the ending kind is
    # scheduled explicitly so the length matrix is exact and both boundary
    # semantics are covered deterministically.
    proc = Process(proc_seed, horizon=length, termination_prob=0.0)
    obs = proc.reset()
    hidden = 0.0
    rows = []
    for t in range(length):
        h_out, p, _ = policy.forward(obs, hidden)
        action = int(action_rng.random() < p)
        _, behavior_logp, _ = policy.logp(obs, hidden, action)
        nxt, reward, _term, _trunc = proc.step(action)
        last = t == length - 1
        if last and ending == 'terminated':
            terminal, truncated = True, False
        elif last and ending == 'truncated':
            terminal, truncated = False, True
        else:
            terminal, truncated = False, False
        if terminal or truncated:
            # Same collector convention as Actor.sample: hand over the
            # auto-reset observation at a boundary row.
            delivered = proc.reset()
        else:
            delivered = nxt
        rows.append(Transition(
            obs, action, reward, delivered, terminal, truncated,
            behavior_logp))
        obs, hidden = delivered, h_out
    return Fragment(
        actor=episode_index, episode=episode_index, start=0,
        version=policy.version, hidden=0.0, rows=tuple(rows))


def build_long_batch(seed=SEED, episodes=EPISODES, length=4096,
                     lag_max=LAG_MAX, chain_state=None, chain_policies=None):
    """Build the canonical ``(state0, batch, meta)`` acceptance workload."""
    if episodes % (lag_max + 1) != 0 and episodes < lag_max + 1:
        raise ValueError('episodes must cover every lag 0..lag_max')
    if chain_state is None or chain_policies is None:
        chain_state, chain_policies = build_lag_chain(seed, lag_max)
    current_version = chain_state.policy.version  # == lag_max after the chain

    lag_rng = random.Random(seed * 101 + length)
    lags = [i % (lag_max + 1) for i in range(episodes)]
    lag_rng.shuffle(lags)

    ending_rng = random.Random(seed * 202 + length)
    endings = (['truncated'] * (episodes // 2)
               + ['terminated'] * (episodes - episodes // 2))
    ending_rng.shuffle(endings)

    fragments = []
    lag_counts = {d: 0 for d in range(lag_max + 1)}
    ending_counts = {'terminated': 0, 'truncated': 0}
    for i in range(episodes):
        lag = lags[i]
        lag_counts[lag] += 1
        ending = endings[i]
        ending_counts[ending] += 1
        behavior_policy = chain_policies[current_version - lag]
        fragment = _sample_long_episode(
            i, length, behavior_policy, ending, seed)
        fragments.append(fragment)
    meta = {
        'seed': seed, 'episodes': episodes, 'length': length,
        'lag_max': lag_max, 'lag_counts': lag_counts,
        'ending_counts': ending_counts,
        'current_version': current_version,
        'total_steps': episodes * length,
        'lags': tuple(lags), 'endings': tuple(endings),
    }
    return chain_state, tuple(fragments), meta


def build_recovery_case(seed=SEED, length=64):
    """Small deterministic good batch plus a future-version bad companion."""
    state, policies = build_lag_chain(seed, LAG_CHAIN_ROUNDS)
    _, good, meta = build_long_batch(
        seed=seed, episodes=8, length=length, lag_max=4,
        chain_state=state, chain_policies=policies)
    # A structurally valid fragment pinned to a version the learner does not
    # yet own: the canonical contract violation that must abort the update.
    base = good[0]
    bad = Fragment(
        actor=base.actor, episode=base.episode + 1000, start=0,
        version=state.policy.version + 1, hidden=base.hidden,
        rows=base.rows)
    return state, good, bad, meta
