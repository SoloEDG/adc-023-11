"""Tests for the memory-efficient full-trajectory chunked trainer."""
import math
import tracemalloc
import unittest

from arl.model import Policy
from arl.learner import update as stock_update
from arl.fragments import Fragment, replay
from arl.longtrain import (
    LongLearner, long_update, stream_episode, direct_spot_check)
from arl.directref import direct_retain_update
from arl.numericref import numeric_gradient
from arl.longworkload import (
    build_lag_chain, build_long_batch, build_recovery_case)
from arl.environment import Process


def _max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


_CHAIN = None
_STATE = None
_BATCH = None


def setUpModule():
    global _CHAIN, _STATE, _BATCH
    _STATE, _CHAIN = build_lag_chain(seed=31, rounds=8)
    _STATE, _BATCH, _META = build_long_batch(
        seed=31, episodes=12, length=128, lag_max=8,
        chain_state=_STATE, chain_policies=_CHAIN)


class Equivalence(unittest.TestCase):
    def test_stream_matches_direct_retention_and_stock(self):
        s_state, s_rep = long_update(_STATE, _BATCH, chunk_size=16)
        d_state, d_rep = direct_retain_update(_STATE, _BATCH)
        k_state, k_results = stock_update(_STATE, _BATCH)
        total = sum(r.count for r in k_results)
        stock_grad = tuple(
            math.fsum(r.gradient[j] * r.count for r in k_results) / total
            for j in range(7))
        self.assertEqual(_max_abs(s_rep.gradient, d_rep.gradient), 0.0)
        self.assertEqual(_max_abs(s_rep.gradient, stock_grad), 0.0)
        self.assertEqual(_max_abs(s_rep.theta, d_rep.theta), 0.0)
        self.assertEqual(_max_abs(s_rep.theta, k_state.policy.theta), 0.0)
        self.assertEqual(_max_abs(s_rep.momentum, k_state.momentum), 0.0)
        self.assertEqual(s_state.policy.version, k_state.policy.version)
        self.assertEqual(s_state.policy.version, d_state.policy.version)
        self.assertEqual(s_state.step, k_state.step)
        self.assertEqual(s_state.step, d_state.step)
        for a, r in zip(s_rep.losses, k_results):
            self.assertEqual(a, r.loss)

    def test_chunk_size_does_not_change_output(self):
        base_state, base_rep = long_update(_STATE, _BATCH, chunk_size=64)
        for cs in (1, 2, 3, 7, 64, 128, 256):
            _, rep = long_update(_STATE, _BATCH, chunk_size=cs)
            self.assertEqual(_max_abs(rep.gradient, base_rep.gradient), 0.0, cs)
            self.assertEqual(_max_abs(rep.theta, base_rep.theta), 0.0, cs)
            self.assertEqual(rep.losses, base_rep.losses, cs)

    def test_numeric_gradient_same_fixed_targets(self):
        _, rep = long_update(_STATE, _BATCH, chunk_size=16)
        fd, _info = numeric_gradient(_STATE, _BATCH, epsilon=1e-6)
        self.assertLess(_max_abs(fd, rep.gradient), 1e-7)

    def test_spot_check_matches_direct_attribution(self):
        learner = LongLearner(_STATE, chunk_size=16)
        positions = (0, 1, 63, 127)
        for idx in (0, 3, 11):
            fragment = _BATCH[idx]
            got = learner.spot_check(fragment, positions)
            ref = direct_spot_check(_STATE.policy, fragment, positions)
            for g, r in zip(got, ref):
                self.assertAlmostEqual(g['target'], r['target'], places=12)
                self.assertAlmostEqual(g['advantage'], r['advantage'], places=12)
                self.assertAlmostEqual(
                    g['behavior_prob'], r['behavior_prob'], places=15)
                self.assertAlmostEqual(
                    g['target_logp'], r['target_logp'], places=15)

    def test_continuation_cut_fragments_match_stock(self):
        # A long episode delivered as two cut fragments: the second enters at
        # the carried hidden state.  Both engines must apply the same
        # fragment-entry gradient truncation contract and match bit-for-bit.
        original = _BATCH[0]
        k = len(original.rows) // 2
        rows = original.rows
        first = Fragment(original.actor, original.episode, original.start,
                         original.version, 0.0, rows[:k])
        cut_hidden = replay(_STATE.policy, first)[0][-1]
        second = Fragment(original.actor, original.episode,
                           original.start + k, original.version,
                           cut_hidden, rows[k:])
        split = (first, second)
        s_state, s_rep = long_update(_STATE, split, chunk_size=8)
        k_state, k_results = stock_update(_STATE, split)
        total = sum(r.count for r in k_results)
        stock_grad = tuple(
            math.fsum(r.gradient[j] * r.count for r in k_results) / total
            for j in range(7))
        self.assertEqual(_max_abs(s_rep.gradient, stock_grad), 0.0)
        self.assertEqual(s_rep.theta, k_state.policy.theta)
        self.assertEqual(s_rep.momentum, k_state.momentum)
        self.assertEqual([r.count for r in k_results], [k, len(rows) - k])

    def test_spot_check_recomputes_from_zero_entry(self):
        # Complete episodes enter at hidden zero; the probe path must not use
        # any stale per-step state.
        fragment = _BATCH[0]
        self.assertEqual(fragment.hidden, 0.0)
        _, probes = stream_episode(
            _STATE.policy, fragment, chunk_size=16, probe_positions=(127,))
        self.assertTrue(math.isfinite(probes[127]['target']))


class CoverageAndContracts(unittest.TestCase):
    def test_lags_and_endings_covered(self):
        _, batch, meta = build_long_batch(
            seed=31, episodes=64, length=256, lag_max=8,
            chain_state=_STATE, chain_policies=_CHAIN)
        self.assertEqual(set(meta['lag_counts']), set(range(9)))
        self.assertTrue(all(v >= 1 for v in meta['lag_counts'].values()))
        self.assertEqual(meta['ending_counts']['terminated'], 32)
        self.assertEqual(meta['ending_counts']['truncated'], 32)
        self.assertTrue(all(len(f.rows) == 256 for f in batch))
        versions = sorted(set(f.version for f in batch))
        self.assertEqual(versions, list(range(8 - 8, 8 + 1)))

    def test_long_horizon_process_modes(self):
        trunc = Process(1, horizon=4096, termination_prob=0.0)
        obs = trunc.reset()
        for t in range(4096):
            obs, reward, terminal, truncated = trunc.step(0)
            self.assertFalse(terminal)
        self.assertTrue(truncated)
        default = Process(1)  # original 13-step horizon / 3.5% termination
        self.assertEqual(default.horizon, 13)
        self.assertAlmostEqual(default.termination_prob, 0.035)
        with self.assertRaises(ValueError):
            Process(1, termination_prob=1.5)

    def test_long_actor_horizon_extension(self):
        from arl.sampling import Actor
        actor = Actor(7, seed=31, horizon=64, termination_prob=0.0)
        fragment = actor.sample(Policy(), 64)
        self.assertEqual(len(fragment.rows), 64)
        self.assertTrue(fragment.rows[-1].truncated)
        self.assertFalse(fragment.rows[-1].terminated)
        # Default constructor remains the original 13-step collector.
        self.assertEqual(Actor(0).env.horizon, 13)

    def test_high_lag_fragments_are_used(self):
        full_state, full = long_update(_STATE, _BATCH, chunk_size=16)
        lag8_version = _STATE.policy.version - 8
        kept = tuple(f for f in _BATCH if f.version != lag8_version)
        _, dropped = direct_retain_update(_STATE, kept)
        self.assertGreater(_max_abs(dropped.gradient, full.gradient), 1e-6)
        self.assertEqual(len(kept) + sum(
            1 for f in _BATCH if f.version == lag8_version), len(_BATCH))


class AtomicRecovery(unittest.TestCase):
    def test_failed_batch_leaves_learner_and_momentum_intact(self):
        state0, good, bad, _meta = build_recovery_case()
        learner = LongLearner(state0, chunk_size=32)
        snapshot = (learner.state.policy.theta, learner.state.momentum,
                    learner.state.step)
        with self.assertRaises(ValueError):
            learner.update([bad])
        self.assertIs(learner.state, state0)
        self.assertEqual(
            (learner.state.policy.theta, learner.state.momentum,
             learner.state.step), snapshot)
        with self.assertRaises(ValueError):
            learner.update([])
        self.assertEqual(
            (learner.state.policy.theta, learner.state.momentum,
             learner.state.step), snapshot)
        report = learner.update(good)
        self.assertEqual(len(report.losses), len(good))
        fresh_state, fresh_report = long_update(state0, good, chunk_size=32)
        self.assertEqual(learner.state.policy.theta,
                         fresh_state.policy.theta)
        self.assertEqual(learner.state.momentum, fresh_state.momentum)
        self.assertEqual(report.gradient, fresh_report.gradient)
        stock_state, _ = stock_update(state0, good)
        self.assertEqual(learner.state.policy.theta,
                         stock_state.policy.theta)
        self.assertEqual(learner.state.momentum, stock_state.momentum)

    def test_functional_update_is_pure_on_error(self):
        state0, _good, bad, _meta = build_recovery_case()
        snapshot_momentum = state0.momentum
        with self.assertRaises(ValueError):
            long_update(state0, [bad])
        # Frozen state is untouched; the failed round commits no momentum.
        self.assertEqual(state0.step, 8)
        self.assertEqual(state0.policy.version, 8)
        self.assertEqual(state0.momentum, snapshot_momentum)


class MemoryOrdering(unittest.TestCase):
    def test_stream_staging_peak_below_direct_retention(self):
        state, policies = build_lag_chain(seed=31, rounds=8)
        state, batch, _ = build_long_batch(
            seed=31, episodes=16, length=512, lag_max=8,
            chain_state=state, chain_policies=policies)

        tracemalloc.start(25)
        _, stream_report = long_update(state, batch, chunk_size=64)
        _, stream_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start(25)
        _, direct_report = direct_retain_update(state, batch)
        _, direct_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertLess(stream_peak, direct_peak)
        self.assertGreater(direct_peak / max(1, stream_peak), 5.0)
        self.assertEqual(len(stream_report.losses), 16)
        self.assertEqual(len(direct_report.losses), 16)


if __name__ == '__main__':
    unittest.main()
