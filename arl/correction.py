"""Importance weights for bounded V-trace contributions."""
import math

def capped_ratio(target_logp, behavior_logp, cap):
    """One per-step capped importance ratio; identical arithmetic to weights()."""
    if cap <= 0:
        raise ValueError('invalid correction inputs')
    return min(cap, math.exp(target_logp - behavior_logp))


def weights(target_logp, behavior_logp, rho_cap=1.0, trace_cap=1.0):
    if len(target_logp) != len(behavior_logp) or min(rho_cap, trace_cap) <= 0:
        raise ValueError('invalid correction inputs')
    ratios = [math.exp(a-b) for a, b in zip(target_logp, behavior_logp)]
    return tuple(min(rho_cap, r) for r in ratios), tuple(min(trace_cap, r) for r in ratios)
