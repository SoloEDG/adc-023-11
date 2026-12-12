"""Same-semantic numerical-gradient reference.

The targets and advantages are built ONCE from the unperturbed round policy
and then frozen.  Only the seven policy/value parameters inside the loss are
perturbed (central differences); targets are never regenerated under a
perturbed policy, which would change the training objective and mix another
semantics into the gradient.
"""
import math

from .model import Policy
from .fragments import replay
from .correction import weights
from .targets import construct
from .learner import TrainState


def fixed_round_targets(state, fragments):
    """Return ``(fragment, targets, advantages)`` fixed for one update round."""
    policy = state.policy
    if not fragments:
        raise ValueError('invalid update')
    fixed = []
    for fragment in fragments:
        if fragment.version > policy.version:
            raise ValueError('future behavior version')
        _, _, logp, values, bootstrap = replay(policy, fragment)
        behavior_logp = tuple(row.behavior_logp for row in fragment.rows)
        rho, trace = weights(logp, behavior_logp)
        targets, advantages = construct(
            fragment.rows, values, bootstrap, rho, trace)
        fixed.append((fragment, targets, advantages))
    return fixed


def batch_loss(policy, fixed):
    """Count-normalized complete-trajectory loss against fixed targets."""
    total_steps = sum(len(f.rows) for f, _, _ in fixed)
    weighted = []
    for fragment, targets, advantages in fixed:
        _, _, logp, values, _ = replay(policy, fragment)
        length = len(fragment.rows)
        episode_loss = math.fsum(
            -lp * a + 0.5 * (v - y) ** 2
            for lp, a, v, y in zip(logp, advantages, values, targets)
        ) / length
        weighted.append(episode_loss * length)
    return math.fsum(weighted) / total_steps


def numeric_gradient(state, fragments, epsilon=1e-6, central=True):
    """Finite-difference total gradient with fixed same-round targets."""
    fixed = fixed_round_targets(state, fragments)
    base_theta = state.policy.theta
    gradient = []
    loss_plus = []
    loss_minus = []
    for j in range(7):
        tp = list(base_theta)
        tm = list(base_theta)
        tp[j] += epsilon
        tm[j] -= epsilon
        lp = batch_loss(Policy(state.policy.version, tuple(tp)), fixed)
        lm = batch_loss(Policy(state.policy.version, tuple(tm)), fixed)
        loss_plus.append(lp)
        loss_minus.append(lm)
        if central:
            gradient.append((lp - lm) / (2.0 * epsilon))
        else:
            base_loss = batch_loss(state.policy, fixed)
            gradient.append((lp - base_loss) / epsilon)
    return tuple(gradient), {
        'epsilon': epsilon, 'central': central,
        'loss_perturbed_plus': tuple(loss_plus),
        'loss_perturbed_minus': tuple(loss_minus),
        'target_episodes': len(fixed),
        'loss_replays_per_round': (14 if central else 8) * len(fragments),
    }


def numeric_update(state, fragments, lr=0.01, beta=0.9, epsilon=1e-6):
    """One full reference training round: FD gradient then same momentum."""
    gradient, info = numeric_gradient(state, fragments, epsilon=epsilon)
    momentum = tuple(beta * m + g for m, g in zip(state.momentum, gradient))
    theta = tuple(w - lr * m for w, m in zip(state.policy.theta, momentum))
    new_state = TrainState(
        Policy(state.policy.version + 1, theta), momentum, state.step + 1)
    return new_state, gradient, momentum, theta, info
