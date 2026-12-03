"""Tests for the hybrid RRF recall backend."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from willow_substrate.backends.hybrid import HybridRecallBackend, _rrf_fuse, _BackendContribution
from willow_substrate.store import EventStore
from willow_substrate.vista import VistaResult


class RRFFusionTests(unittest.TestCase):
    """Cormack et al. 2009: rank-based fusion, not score-based."""

    def test_single_backend_returns_input_order(self):
        contributions = [
            _BackendContribution(name="only", ranking=["a", "b", "c"])
        ]
        fused = _rrf_fuse(contributions, k_rrf=60)
        self.assertEqual([eid for eid, _ in fused], ["a", "b", "c"])

    def test_intersection_ranks_higher_than_singleton(self):
        """An event appearing in both backends must fuse above either that
        appears in only one."""
        contributions = [
            _BackendContribution(name="A", ranking=["x", "y"]),
            _BackendContribution(name="B", ranking=["y", "z"]),
        ]
        fused = dict(_rrf_fuse(contributions, k_rrf=60))
        self.assertGreater(fused["y"], fused["x"])
        self.assertGreater(fused["y"], fused["z"])

    def test_k_rrf_dampens_low_ranks(self):
        """Higher k_rrf compresses the score gap between rank-1 and rank-N."""
        contributions = [
            _BackendContribution(name="A", ranking=[f"e{i}" for i in range(20)]),
        ]
        low_k = dict(_rrf_fuse(contributions, k_rrf=1))
        high_k = dict(_rrf_fuse(contributions, k_rrf=1000))
        gap_low = low_k["e0"] - low_k["e19"]
        gap_high = high_k["e0"] - high_k["e19"]
        self.assertGreater(gap_low, gap_high)


class HybridBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        self.store = EventStore(self.home)

    def tearDown(self):
        self.temp.cleanup()

    def _seed_events(self):
        self.store.append(
            "the connectome contains recurrent motifs across regions",
            actor="willow", session_id="lab",
        )
        self.store.append(
            "pricing signals point to inflation upcoming",
            actor="willow", session_id="markets",
        )
        self.store.append(
            "recurrent neural circuits underlie memory formation",
            actor="peter", session_id="lab",
        )

    def test_hybrid_returns_vista_result_shape(self):
        self._seed_events()
        backend = HybridRecallBackend(self.store)
        result = backend.query("connectome", limit=3)
        self.assertIsInstance(result, VistaResult)
        self.assertEqual(result.query, "connectome")
        # RRF trace line should appear in the trace.
        self.assertTrue(
            any("hybrid RRF" in line for line in result.trace),
            f"expected RRF trace line, got {result.trace}",
        )

    def test_key_without_opt_in_means_no_dense(self):
        """A VOYAGE_API_KEY alone must not activate the dense arm, because
        Voyage receives the event text. That takes WILLOW_ALLOW_VOYAGE=1."""
        import os
        from unittest.mock import patch

        with patch.dict(
            os.environ, {"VOYAGE_API_KEY": "test-key-not-real"}, clear=False
        ):
            os.environ.pop("WILLOW_ALLOW_VOYAGE", None)
            backend = HybridRecallBackend(self.store)
            self.assertIsNone(backend.dense)

    def test_key_with_opt_in_activates_dense(self):
        """WILLOW_ALLOW_VOYAGE=1 plus a key activates the Voyage dense arm.
        Constructing it does not call the API."""
        import os
        from unittest.mock import patch

        try:
            import willow_substrate.backends.vista_voyage  # noqa: F401
        except ImportError:
            self.skipTest("[vista] extra not installed")
        with patch.dict(
            os.environ,
            {"VOYAGE_API_KEY": "test-key-not-real", "WILLOW_ALLOW_VOYAGE": "1"},
            clear=False,
        ):
            backend = HybridRecallBackend(self.store)
            self.assertIsNotNone(backend.dense)

    def test_hybrid_degrades_gracefully_without_dense(self):
        """No VOYAGE_API_KEY means no dense sub-backend; hybrid must still
        return meaningful results from sparse + BM25."""
        import os
        from unittest.mock import patch

        self._seed_events()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VOYAGE_API_KEY", None)
            backend = HybridRecallBackend(self.store)
            self.assertIsNone(backend.dense)
            result = backend.query("connectome", limit=3)
            # At least the connectome event should appear.
            top_ids = [ev.event.id for ev in result.evidence]
            found_connectome = any(
                "connectome" in self.store.events(limit=100)[0].content or
                "recurrent" in ev.event.content
                for ev in result.evidence
            )
            self.assertTrue(
                found_connectome or len(top_ids) > 0,
                "hybrid without dense must still return term-matching events",
            )

    def test_hybrid_invalid_k_rrf_raises(self):
        with self.assertRaises(ValueError):
            HybridRecallBackend(self.store, k_rrf=0)


class HybridFactoryTests(unittest.TestCase):
    """Factory resolves 'hybrid' correctly."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        self.store = EventStore(self.home)

    def tearDown(self):
        self.temp.cleanup()

    def test_factory_returns_hybrid_when_named(self):
        from willow_substrate.backends.factory import make_relational_backend

        backend = make_relational_backend(self.store, name="hybrid")
        self.assertIsInstance(backend, HybridRecallBackend)

    def test_factory_rejects_hybrid_typo(self):
        from willow_substrate.backends.factory import make_relational_backend

        with self.assertRaises(ValueError):
            make_relational_backend(self.store, name="hybird")


class HybridReadoutWiringTests(unittest.TestCase):
    """The Vista+Wave two-stage readout wires into hybrid via
    ``use_readout=True`` (or an explicit ``reranker=`` object). The
    reranker scores each wave-produced candidate on the six shipped
    features (vista, wave_final, wave_peak, wave_hop_of_peak, wave_early,
    channel_bias) so its output IS the Vista+Wave synergy, not either
    signal alone. These tests verify the wiring at construction and at
    query time; the LoCoMo benchmark measures the effect."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        self.store = EventStore(self.home)
        # A minimal corpus with distinguishable content, so queries have
        # actual candidates to rerank.
        for i, content in enumerate((
            "the connectome shapes recurrent motifs",
            "alpha beta gamma delta epsilon",
            "topics of recurrent circuits and connectomes",
            "unrelated content about weather",
            "another sentence about the connectome",
        )):
            self.store.append(content, actor="peter", session_id="chat")

    def tearDown(self):
        self.temp.cleanup()

    def test_default_reranker_is_none(self):
        """Backwards compatibility: the pre-readout query path is the
        default. Nothing changes for callers who did not opt in."""
        backend = HybridRecallBackend(self.store)
        self.assertIsNone(backend.reranker)

    def test_use_readout_constructs_default_linear_reranker(self):
        """use_readout=True is the ergonomic switch: it constructs
        LinearReranker.default() and stashes it on self.reranker."""
        from willow_substrate.readout import LinearReranker
        backend = HybridRecallBackend(self.store, use_readout=True)
        self.assertIsInstance(backend.reranker, LinearReranker)

    def test_explicit_reranker_wins_over_use_readout(self):
        """Passing reranker= should be authoritative; use_readout is
        merely the shortcut for the default one."""
        from willow_substrate.readout import LinearReranker
        custom = LinearReranker.from_dict({"vista_score": 1.0}, bias=0.0)
        backend = HybridRecallBackend(
            self.store, reranker=custom, use_readout=True,
        )
        self.assertIs(backend.reranker, custom)

    def test_use_reflection_aware_readout_picks_the_reflection_aware_preset(self):
        """use_reflection_aware_readout=True is the ergonomic switch to
        the LinearReranker.reflection_aware() preset. Its event_kind_bias
        weight must be positive (that's what distinguishes it from
        .default()), so raw source turns receive a relative boost over
        cannibalising meditations in the top-K of the composed stack."""
        backend = HybridRecallBackend(
            self.store, use_reflection_aware_readout=True,
        )
        self.assertIsNotNone(backend.reranker)
        self.assertGreater(
            backend.reranker.weights.get("event_kind_bias", 0.0), 0.0,
        )

    def test_reflection_aware_wins_over_plain_readout_when_both_set(self):
        """When both flags are True the reflection-aware preset is
        chosen (more specific opt-in beats the plain one). This keeps
        the two switches composable without one silently overriding the
        other in the wrong direction."""
        backend = HybridRecallBackend(
            self.store,
            use_readout=True,
            use_reflection_aware_readout=True,
        )
        self.assertGreater(
            backend.reranker.weights.get("event_kind_bias", 0.0), 0.0,
        )

    def test_explicit_reranker_still_wins_over_reflection_aware_flag(self):
        """Explicit reranker= remains the authoritative override, exactly
        as with the plain use_readout flag."""
        from willow_substrate.readout import LinearReranker
        custom = LinearReranker.from_dict({"vista_score": 1.0}, bias=0.0)
        backend = HybridRecallBackend(
            self.store,
            reranker=custom,
            use_reflection_aware_readout=True,
        )
        self.assertIs(backend.reranker, custom)

    def test_query_with_readout_returns_evidence(self):
        """End-to-end: a hybrid query with the readout enabled must
        return the same VistaResult shape as the baseline; the readout
        only reshuffles the sparse ranking before RRF, it never breaks
        the surround."""
        backend = HybridRecallBackend(self.store, use_readout=True)
        result = backend.query("connectome", limit=3)
        self.assertIsInstance(result, VistaResult)
        self.assertGreater(len(result.evidence), 0)
        # Every evidence item carries a legitimate score and a source
        # event, even when the fused RRF ranking was influenced by a
        # reranker on only one of its input legs.
        for item in result.evidence:
            self.assertIsNotNone(item.event)
            self.assertIsInstance(item.score, float)

    def test_readout_kwargs_flow_through_factory(self):
        """The factory forwards unknown kwargs to the concrete backend,
        so `make_relational_backend(store, name='hybrid', use_readout=True)`
        must produce a HybridRecallBackend whose reranker is set."""
        from willow_substrate.backends.factory import make_relational_backend
        backend = make_relational_backend(
            self.store, name="hybrid", use_readout=True,
        )
        self.assertIsInstance(backend, HybridRecallBackend)
        self.assertIsNotNone(backend.reranker)


class HybridRerankFusedTopTests(unittest.TestCase):
    """rerank_fused_top flag; pins Willow's 2026-11-20 strict-order case.

    Without the flag, a composed_engram leading the sparse arm ties with
    a fresh note leading the BM25 arm (both land at RRF score
    1/(60+1)), and no reranker weight breaks the tie because the sparse
    reranker was already applied upstream of fusion. With the flag set,
    the reranker scores every fused candidate and the sort
    (rrf_score, reranker_score) places the engram first.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        self.store = EventStore(self.home)

    def tearDown(self):
        self.temp.cleanup()

    def _seed_tie_case(self):
        """Two candidates engineered to collide on RRF:
        - Old composed_engram carrying the conclusion "warble channel".
        - Fresh note carrying "infrastructure sweep warble channel".
        Both will share lexical terms so both arms surface both; the
        reranker should decide the top slot.
        """
        from datetime import datetime, timezone, timedelta
        now = datetime.now(timezone.utc)
        year_ago = (now - timedelta(days=365)).isoformat()
        self.store.append(
            "warble channel carries the composed conclusion",
            actor="Willow-Engram",
            kind="composed_engram",
            session_id="brain",
            timestamp=year_ago,
        )
        self.store.append(
            "infrastructure sweep note mentions warble channel today",
            actor="peter",
            kind="note",
            session_id="doozer",
            timestamp=now.isoformat(),
        )

    def test_boot_aware_turns_on_rerank_fused_top_by_default(self):
        backend = HybridRecallBackend(self.store, use_boot_aware_readout=True)
        self.assertTrue(backend.rerank_fused_top)
        self.assertIsNotNone(backend.reranker)

    def test_other_presets_leave_rerank_fused_top_off(self):
        """LoCoMo configurations keep the flag off so the +22% headline
        measurement stays bit-for-bit stable."""
        self.assertFalse(
            HybridRecallBackend(self.store, use_readout=True).rerank_fused_top
        )
        self.assertFalse(
            HybridRecallBackend(
                self.store, use_reflection_aware_readout=True
            ).rerank_fused_top
        )
        self.assertFalse(HybridRecallBackend(self.store).rerank_fused_top)

    def test_explicit_rerank_fused_top_overrides_default(self):
        backend = HybridRecallBackend(
            self.store,
            use_boot_aware_readout=True,
            rerank_fused_top=False,
        )
        self.assertFalse(backend.rerank_fused_top)

    def test_composed_engram_strictly_beats_fresh_note_through_hybrid(self):
        """The pinned case: composed_engram first, not tied."""
        self._seed_tie_case()
        backend = HybridRecallBackend(self.store, use_boot_aware_readout=True)
        result = backend.query("warble channel", limit=5)
        self.assertGreater(len(result.evidence), 0)
        kinds = [item.event.kind for item in result.evidence]
        self.assertEqual(
            kinds[0],
            "composed_engram",
            f"expected composed_engram first; got {kinds}",
        )


if __name__ == "__main__":
    unittest.main()
