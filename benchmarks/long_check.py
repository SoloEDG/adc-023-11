"""Acceptance verification for the memory-efficient full-trajectory engine.

Implements the exact protocol of the optimization task:

* seed 31, 64 episodes, lengths 256 and 4096, policy lag 0..8;
* identical-output comparison against the direct whole-episode retention
  reference (``arl.directref``) and the stock ``arl.learner.update``;
* target absolute error <= 1e-10, gradient/parameter error <= 1e-8;
* both true termination and time truncation covered, every lag kept;
* independent peak accounting for input / output / training staging
  (tracemalloc windows in fresh subprocesses, plus recursive object size and
  process RSS); the long-load staging peak must be below the direct reference;
* five-round median wall/CPU time of the chunked engine versus the same
  semantic numerical-gradient reference (per-parameter independent central
  perturbations, fixed same-round targets/advantages, full-trajectory loss
  recomputation; every recompute is inside the timed call);
* error-input abort leaves the same learner able to complete the next good
  batch with no partial momentum.

Usage:
    python3 -m benchmarks.long_check                 # full protocol + report
    python3 benchmarks/long_check.py --lengths 256  # subset for iteration
    python3 -m benchmarks.long_check --mem-probe --engine stream --L 4096
"""
import argparse
import dataclasses
import gc
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arl.longworkload import (  # noqa: E402
    SEED, EPISODES, LAG_MAX, build_lag_chain, build_long_batch,
    build_recovery_case)
from arl.longtrain import LongLearner, long_update, stream_episode, direct_spot_check  # noqa: E402
from arl.directref import direct_retain_update  # noqa: E402
from arl.learner import update as stock_update  # noqa: E402
from arl.numericref import numeric_gradient, numeric_update  # noqa: E402

TARGET_TOL = 1e-10
GRAD_TOL = 1e-8
PARAM_TOL = 1e-8
CHUNK_SIZE = 256
FD_EPS = 1e-6
TIMING_ROUNDS = 5
SPOT_POSITIONS = (0, 37, 128, 255)


def deep_size(obj, seen=None):
    """Recursive approximate retained Python object size (shared ids counted once)."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    total = sys.getsizeof(obj)
    if isinstance(obj, (str, bytes, bytearray)):
        return total
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += deep_size(k, seen) + deep_size(v, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            total += deep_size(v, seen)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            total += deep_size(getattr(obj, field.name), seen)
        d = getattr(obj, '__dict__', None)
        if d:
            total += deep_size(d, seen)
    elif hasattr(obj, '__dict__'):
        total += deep_size(obj.__dict__, seen)
    return total


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def time_rounds(fn, rounds=TIMING_ROUNDS, warmup=1):
    for _ in range(warmup):
        fn()
    walls, cpus = [], []
    for _ in range(rounds):
        tw = time.perf_counter()
        tc = time.process_time()
        fn()
        walls.append(time.perf_counter() - tw)
        cpus.append(time.process_time() - tc)
    return {
        'wall_rounds': walls,
        'wall_median': statistics.median(walls),
        'cpu_rounds': cpus,
        'cpu_median': statistics.median(cpus),
    }


# ---------------------------------------------------------------- memory probe

def mem_probe(engine, length):
    """One clean tracemalloc window in a fresh interpreter."""
    chain_state, chain_policies = build_lag_chain(SEED, LAG_MAX)
    result = {'engine': engine, 'L': length, 'seed': SEED,
              'chunk_size': CHUNK_SIZE}
    if engine == 'input':
        tracemalloc.start(25)
        _, batch, meta = build_long_batch(
            SEED, EPISODES, length, LAG_MAX, chain_state, chain_policies)
        cur, peak = tracemalloc.get_traced_memory()
        result.update({
            'trace_current_bytes': cur, 'trace_peak_bytes': peak,
            'deep_retained_bytes': deep_size(batch),
            'total_steps': meta['total_steps']})
        tracemalloc.stop()
    else:
        state, batch, meta = build_long_batch(
            SEED, EPISODES, length, LAG_MAX, chain_state, chain_policies)
        report = None
        tracemalloc.start(25)
        if engine == 'stream':
            _, report = long_update(state, batch, chunk_size=CHUNK_SIZE)
        elif engine == 'direct':
            _, report = direct_retain_update(state, batch)
        elif engine == 'stock':
            _, results = stock_update(state, batch)
            report = results
        else:
            raise ValueError(engine)
        cur, peak = tracemalloc.get_traced_memory()
        result.update({
            'trace_current_bytes': cur, 'trace_peak_bytes': peak,
            'output_deep_bytes': deep_size(report),
            'total_steps': meta['total_steps']})
        tracemalloc.stop()
    result['rss_maxrss_kb'] = resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, sort_keys=True))
    return result


def run_mem_probe_subprocess(engine, length, chunk_size=CHUNK_SIZE):
    cmd = [sys.executable, os.path.abspath(__file__),
           '--mem-probe', '--engine', engine, '--L', str(length),
           '--chunk', str(chunk_size)]
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True,
                         text=True, env=env, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(
            f'mem probe {engine} L={length} failed:\n{proc.stderr[-4000:]}')
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith('{')]
    if not lines:
        raise RuntimeError(f'no probe output: {proc.stdout[-2000:]}')
    return json.loads(lines[-1])


# ----------------------------------------------------------------- correctness

def exhaustive_target_errors(state, batch):
    """Probe every position of representative episodes through the engine."""
    policy = state.policy
    worst_target = worst_adv = 0.0
    checked_episodes = 0
    for idx, fragment in enumerate(batch):
        lag = LAG_MAX - fragment.version  # version = 8 - lag
        ending_term = fragment.rows[-1].terminated
        # every ending x lag extreme/mid combination at least once
        if not ((lag in (0, 4, 8) and (idx % 7 == 0))
                 or idx in (0, 1, 2, 3)):
            continue
        positions = range(len(fragment.rows))
        _, probes = stream_episode(
            policy, fragment, chunk_size=CHUNK_SIZE,
            probe_positions=positions)
        ref = direct_spot_check(policy, fragment, list(positions))
        ref_by_pos = {r['position']: r for r in ref}
        for t, probe in probes.items():
            reference = ref_by_pos[t]
            worst_target = max(worst_target, abs(probe['target'] - reference['target']))
            worst_adv = max(worst_adv, abs(probe['advantage'] - reference['advantage']))
        checked_episodes += 1
    return {'target_max_abs_err': worst_target,
            'advantage_max_abs_err': worst_adv,
            'exhaustive_episodes_checked': checked_episodes}


def spot_check_report(state, batch):
    learner = LongLearner(state, chunk_size=CHUNK_SIZE)
    worst_target = worst_adv = worst_behavior_prob = worst_target_logp = 0.0
    checks = 0
    sample_rows = []
    for idx, fragment in enumerate(batch):
        positions = [p for p in SPOT_POSITIONS if p < len(fragment.rows)]
        got = learner.spot_check(fragment, positions)
        ref = direct_spot_check(state.policy, fragment, positions)
        for g, r in zip(got, ref):
            worst_target = max(worst_target, abs(g['target'] - r['target']))
            worst_adv = max(worst_adv, abs(g['advantage'] - r['advantage']))
            worst_behavior_prob = max(
                worst_behavior_prob,
                abs(g['behavior_prob'] - r['behavior_prob']))
            worst_target_logp = max(
                worst_target_logp, abs(g['target_logp'] - r['target_logp']))
            checks += 1
            if idx in (0, 31, 63) and g['position'] in (0, len(fragment.rows) - 1):
                sample_rows.append({
                    'episode': idx, 'position': g['position'],
                    'version': fragment.version,
                    'terminated': g['terminated'], 'truncated': g['truncated'],
                    'target': g['target'], 'advantage': g['advantage'],
                    'behavior_prob': g['behavior_prob'],
                    'target_action_prob': g['target_action_prob'],
                    'rho': g['rho'], 'trace': g['trace']})
    return {
        'positions_per_episode': SPOT_POSITIONS,
        'checks': checks,
        'target_max_abs_err': worst_target,
        'advantage_max_abs_err': worst_adv,
        'behavior_prob_max_abs_err': worst_behavior_prob,
        'target_logp_max_abs_err': worst_target_logp,
        'samples': sample_rows[:12],
    }


def verify_length(length, rounds):
    state0, batch, meta = build_long_batch(SEED, EPISODES, length, LAG_MAX)
    out = {'meta': meta}

    # --- identical-output references ---------------------------------------
    s_state, s_rep = long_update(state0, batch, chunk_size=CHUNK_SIZE)
    d_state, d_rep = direct_retain_update(state0, batch)
    k_state, k_results = stock_update(state0, batch)

    grad_err_direct = max_abs(s_rep.gradient, d_rep.gradient)
    total_steps = sum(r.count for r in k_results)
    stock_gradient = tuple(
        math.fsum(r.gradient[j] * r.count for r in k_results) / total_steps
        for j in range(7))
    grad_err_stock = max_abs(s_rep.gradient, stock_gradient)
    theta_err_direct = max_abs(s_rep.theta, d_rep.theta)
    theta_err_stock = max_abs(s_rep.theta, k_state.policy.theta)
    mom_err_direct = max_abs(s_rep.momentum, d_rep.momentum)
    mom_err_stock = max_abs(s_rep.momentum, k_state.momentum)
    loss_err_direct = max(abs(a - b) for a, b in zip(s_rep.losses, d_rep.losses))
    loss_err_stock = max(
        abs(a - r.loss) for a, r in zip(s_rep.losses, k_results))

    # chunk-size invariance (the schedule must not change the math)
    chunk_variants = {}
    for cs in (1, 7, 64, length if length <= 1024 else 1024):
        cs_state, cs_rep = long_update(state0, batch, chunk_size=cs)
        chunk_variants[str(cs)] = {
            'gradient_max_abs_vs_default': max_abs(cs_rep.gradient, s_rep.gradient),
            'theta_max_abs_vs_default': max_abs(cs_rep.theta, s_rep.theta),
        }

    # --- fixed-target numerical gradient reference -------------------------
    fd_grad, fd_info = numeric_gradient(state0, batch, epsilon=FD_EPS)
    fd_grad_err = max_abs(fd_grad, s_rep.gradient)
    fd_grad_rel = max(abs(a - b) / max(1e-12, abs(b))
                      for a, b in zip(fd_grad, s_rep.gradient))

    # --- coverage / no dropped high-lag fragments --------------------------
    lag_versions = sorted(set(f.version for f in batch))
    lag8_fragments = [f for f in batch if f.version == state0.policy.version - LAG_MAX]
    dropped_state, dropped_rep = direct_retain_update(
        state0, tuple(f for f in batch if f.version != state0.policy.version - LAG_MAX))
    lag8_gradient_delta = max_abs(dropped_rep.gradient, s_rep.gradient)
    coverage = {
        'lag_versions_present': lag_versions,
        'all_lags_0_to_8_present': lag_versions == list(range(
            state0.policy.version - LAG_MAX, state0.policy.version + 1)),
        'lag8_episode_count': len(lag8_fragments),
        'all_counts_equal_length': all(c == length for c in s_rep.counts),
        'all_losses_finite': all(math.isfinite(x) for x in s_rep.losses),
        'ending_counts': meta['ending_counts'],
        'both_endings_present': all(v > 0 for v in meta['ending_counts'].values()),
        'dropping_lag8_changes_gradient_max_abs': lag8_gradient_delta,
        'lag8_is_used': lag8_gradient_delta > 0.0,
    }

    # --- target / attribution checks ---------------------------------------
    exhaustive = exhaustive_target_errors(state0, batch)
    spots = spot_check_report(state0, batch)

    # On-demand spot attribution always recomputes the whole episode; time it
    # explicitly so recompute cost is never hidden from the accounting.
    probe_fragment = batch[0]
    probe_positions = (0, length // 2, length - 1)
    timing_learner = LongLearner(state0, chunk_size=CHUNK_SIZE)
    timing_learner.spot_check(probe_fragment, probe_positions)  # warm
    spot_seconds = []
    for _ in range(3):
        t0 = time.perf_counter()
        timing_learner.spot_check(probe_fragment, probe_positions)
        spot_seconds.append(time.perf_counter() - t0)
    spot_recompute_timing = {
        'calls': 3, 'positions': list(probe_positions),
        'seconds': spot_seconds,
        'median_seconds': statistics.median(spot_seconds),
        'scope': 'each spot_check runs the full chunked replay/reverse recompute',
    }

    # --- memory: independent fresh-process probes --------------------------
    mem = {}
    for engine in ('input', 'stream', 'direct', 'stock'):
        mem[engine] = run_mem_probe_subprocess(engine, length, CHUNK_SIZE)
    staging = {
        'stream_peak_bytes': mem['stream']['trace_peak_bytes'],
        'direct_peak_bytes': mem['direct']['trace_peak_bytes'],
        'stock_peak_bytes': mem['stock']['trace_peak_bytes'],
        'input_peak_bytes': mem['input']['trace_peak_bytes'],
        'input_retained_deep_bytes': mem['input']['deep_retained_bytes'],
        'output_stream_deep_bytes': mem['stream']['output_deep_bytes'],
        'output_direct_deep_bytes': mem['direct']['output_deep_bytes'],
        'stream_traced_current_bytes': mem['stream']['trace_current_bytes'],
        'direct_traced_current_bytes': mem['direct']['trace_current_bytes'],
        'rss_maxrss_kb': {
            'input': mem['input']['rss_maxrss_kb'],
            'stream': mem['stream']['rss_maxrss_kb'],
            'direct': mem['direct']['rss_maxrss_kb'],
            'stock': mem['stock']['rss_maxrss_kb']},
        'staging_stream_lt_direct':
            mem['stream']['trace_peak_bytes'] < mem['direct']['trace_peak_bytes'],
        'staging_reduction_ratio_direct_over_stream':
            mem['direct']['trace_peak_bytes'] / mem['stream']['trace_peak_bytes'],
    }

    # --- timing: five rounds each, everything recomputed inside --------------
    gc.collect()
    timing_stream = time_rounds(
        lambda: long_update(state0, batch, chunk_size=CHUNK_SIZE), rounds)
    gc.collect()
    timing_direct = time_rounds(
        lambda: direct_retain_update(state0, batch), rounds)
    gc.collect()
    timing_stock = time_rounds(
        lambda: stock_update(state0, batch), rounds)
    gc.collect()
    timing_numeric = time_rounds(
        lambda: numeric_update(state0, batch, epsilon=FD_EPS), rounds)
    timing = {
        'stream_chunked': timing_stream,
        'direct_retention': timing_direct,
        'stock_learner': timing_stock,
        'numeric_gradient_reference': timing_numeric,
        'numeric_replays_per_round': fd_info['loss_replays_per_round']
        + EPISODES,  # + the one fixed-target replay batch
        'median_wall_ratio_numeric_over_stream':
            timing_numeric['wall_median'] / timing_stream['wall_median'],
        'stream_median_le_numeric_median':
            timing_stream['wall_median'] <= timing_numeric['wall_median'],
    }

    out['numeric'] = {
        'target_exhaustive': exhaustive,
        'spot_check': spots,
        'loss_max_abs_err_vs_direct': loss_err_direct,
        'loss_max_abs_err_vs_stock': loss_err_stock,
        'gradient_max_abs_err_vs_direct': grad_err_direct,
        'gradient_max_abs_err_vs_stock': grad_err_stock,
        'momentum_max_abs_err_vs_direct': mom_err_direct,
        'momentum_max_abs_err_vs_stock': mom_err_stock,
        'theta_max_abs_err_vs_direct': theta_err_direct,
        'theta_max_abs_err_vs_stock': theta_err_stock,
        'chunk_invariance': chunk_variants,
        'fd_gradient_max_abs_err': fd_grad_err,
        'fd_gradient_max_rel_err': fd_grad_rel,
        'fd_epsilon': FD_EPS,
        'fd_gradient': list(fd_grad),
        'engine_gradient': list(s_rep.gradient),
        'spot_recompute_timing': spot_recompute_timing,
    }
    out['coverage'] = coverage
    out['memory'] = staging
    out['timing'] = timing
    out['gates'] = {
        'target_abs_le_1e-10': max(
            exhaustive['target_max_abs_err'],
            spots['target_max_abs_err']) <= TARGET_TOL,
        'gradient_abs_le_1e-8': max(
            grad_err_direct, grad_err_stock) <= GRAD_TOL,
        'parameter_abs_le_1e-8': max(
            theta_err_direct, theta_err_stock,
            mom_err_direct, mom_err_stock) <= PARAM_TOL,
        'memory_staging_stream_lt_direct': staging['staging_stream_lt_direct'],
        'time_stream_median_le_numeric':
            timing['stream_median_le_numeric_median'],
        'coverage_complete': coverage['all_lags_0_to_8_present']
        and coverage['both_endings_present']
        and coverage['all_counts_equal_length'] and coverage['lag8_is_used'],
    }
    return out


def verify_recovery():
    state0, good, bad, meta = build_recovery_case()
    learner = LongLearner(state0, chunk_size=32)
    before = (learner.state.policy.theta, learner.state.momentum,
              learner.state.step)
    raised = None
    try:
        learner.update([bad])
    except ValueError as exc:
        raised = str(exc)
    after_failed = (learner.state.policy.theta, learner.state.momentum,
                    learner.state.step)
    state_unchanged = before == after_failed and learner.state is state0

    empty_raised = False
    try:
        learner.update([])
    except ValueError:
        empty_raised = True
    after_empty = (learner.state.policy.theta, learner.state.momentum,
                   learner.state.step)
    empty_state_unchanged = after_empty == before

    report = learner.update(good)
    fresh_state, fresh_report = long_update(state0, good, chunk_size=32)
    stock_state, _ = stock_update(state0, good)
    matches_fresh = (
        learner.state.policy.theta == fresh_state.policy.theta
        and learner.state.momentum == fresh_state.momentum
        and learner.state.step == fresh_state.step)
    vs_stock_theta = max_abs(learner.state.policy.theta, stock_state.policy.theta)
    vs_stock_mom = max_abs(learner.state.momentum, stock_state.momentum)
    return {
        'bad_input_error': raised,
        'bad_input_raised_valueerror': raised is not None,
        'state_identity_and_values_unchanged_after_abort': state_unchanged,
        'empty_batch_raised': empty_raised,
        'state_unchanged_after_empty_abort': empty_state_unchanged,
        'next_good_update_succeeded': len(report.losses) == len(good),
        'next_good_matches_fresh_functional_update': matches_fresh,
        'next_good_theta_max_abs_vs_stock': vs_stock_theta,
        'next_good_momentum_max_abs_vs_stock': vs_stock_mom,
        'no_partial_momentum': state_unchanged and empty_state_unchanged
        and matches_fresh and vs_stock_theta <= PARAM_TOL
        and vs_stock_mom <= PARAM_TOL,
        'gates': {
            'recovery': bool(raised) and state_unchanged and empty_raised
            and empty_state_unchanged and matches_fresh
            and vs_stock_theta <= PARAM_TOL
            and vs_stock_mom <= PARAM_TOL},
    }


def main():
    global CHUNK_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument('--lengths', default='256,4096')
    parser.add_argument('--rounds', type=int, default=TIMING_ROUNDS)
    parser.add_argument('--chunk', type=int, default=CHUNK_SIZE)
    parser.add_argument('--mem-probe', action='store_true')
    parser.add_argument('--engine', choices=('input', 'stream', 'direct', 'stock'))
    parser.add_argument('--L', type=int, default=4096)
    args = parser.parse_args()

    CHUNK_SIZE = args.chunk

    if args.mem_probe:
        mem_probe(args.engine, args.L)
        return 0

    lengths = [int(x) for x in args.lengths.split(',') if x.strip()]
    report = {
        'title': 'adc-023 long full-trajectory memory optimization verification',
        'spec': {'seed': SEED, 'episodes': EPISODES, 'lengths': lengths,
                 'lag_max': LAG_MAX, 'lr': 0.01, 'beta': 0.9, 'gamma': 0.97,
                 'chunk_size': CHUNK_SIZE, 'fd_epsilon': FD_EPS,
                 'timing_rounds': args.rounds,
                 'target_tol': TARGET_TOL, 'gradient_tol': GRAD_TOL,
                 'param_tol': PARAM_TOL},
        'environment': {'python': sys.version.split()[0],
                        'platform': platform.platform(),
                        'machine': platform.machine(),
                        'cpu_count': os.cpu_count(),
                        'stdlib_only': True},
        'memory_methodology': {
            'input_peak_bytes': 'tracemalloc peak in a fresh subprocess while '
                'constructing the 64 episodes (lag chain built untraced first); '
                'deep_retained_bytes is a recursive sizeof cross-check',
            'output_bytes': 'recursive retained size of the caller-facing '
                'BatchReport plus tracemalloc current after the update returns',
            'staging_peak_bytes': 'tracemalloc peak inside one update window in '
                'a fresh subprocess, inputs prebuilt and excluded; the window '
                'includes every chunk replay/recompute allocation; identical '
                'instrumentation for stream/direct/stock',
            'rss_maxrss_kb': 'process high-water RSS from getrusage, supplemental '
                'only (includes interpreter and allocator arenas)',
            'gate_metric': 'staging_peak_bytes stream vs direct',
        },
        'loads': {},
        'recovery': verify_recovery(),
    }
    all_gates = True
    for length in lengths:
        print(f'[long_check] verifying length={length} ...', flush=True)
        load_report = verify_length(length, args.rounds)
        report['loads'][str(length)] = load_report
        gates = load_report['gates']
        for name, ok in gates.items():
            print(f'  gate {name}: {"PASS" if ok else "FAIL"}')
        m = load_report['memory']
        print(f"  memory staging peaks bytes: stream={m['stream_peak_bytes']} "
              f"direct={m['direct_peak_bytes']} stock={m['stock_peak_bytes']} "
              f"(direct/stream={m['staging_reduction_ratio_direct_over_stream']:.2f}x)")
        t = load_report['timing']
        print(f"  median wall seconds: stream={t['stream_chunked']['wall_median']:.4f} "
              f"direct={t['direct_retention']['wall_median']:.4f} "
              f"stock={t['stock_learner']['wall_median']:.4f} "
              f"fd_ref={t['numeric_gradient_reference']['wall_median']:.4f} "
              f"(fd/stream={t['median_wall_ratio_numeric_over_stream']:.2f}x)")
        n = load_report['numeric']
        print(f"  max errors vs direct: target(exhaustive)="
              f"{n['target_exhaustive']['target_max_abs_err']:.3e} "
              f"grad={n['gradient_max_abs_err_vs_direct']:.3e} "
              f"theta={n['theta_max_abs_err_vs_direct']:.3e} "
              f"loss={n['loss_max_abs_err_vs_direct']:.3e} "
              f"fd_grad={n['fd_gradient_max_abs_err']:.3e}")
        print(f"  spot recompute median: "
              f"{n['spot_recompute_timing']['median_seconds']:.4f}s per call "
              f"(full-episode recompute, counted)")
        all_gates = all_gates and all(gates.values())
    all_gates = all_gates and all(report['recovery']['gates'].values())
    report['all_pass'] = all_gates

    reports_dir = os.path.join(REPO_ROOT, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    out_path = os.path.join(reports_dir, 'long_check_report.json')
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f'[long_check] report written to {out_path}')
    print(f'[long_check] ALL GATES: {"PASS" if all_gates else "FAIL"}')
    return 0 if all_gates else 1


if __name__ == '__main__':
    sys.exit(main())
