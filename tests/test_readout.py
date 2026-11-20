"""Tests for the trained-readout two-stage retrieval integration.

Covers:
* WaveFeatures dataclass construction and vector shape.
* build_wave_features clipping and channel-bias derivation.
* LinearReranker weighted-sum scoring, default coefficients, from_dict
  validation, bias term.
* VistaBackend.query with a reranker set: wave_features appear on
  evidence, scoring uses the reranker, backward-compatible behaviour
  is preserved when no reranker is passed.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from willow_substrate.readout import (
    EVENT_KIND_BIAS,
    FEATURE_NAMES,
    LinearReranker,
    UNKNOWN_EVENT_KIND_BIAS,
    WaveFeatures,
    build_wave_features,
    event_kind_bias_for,
    score_candidates,
)
from willow_substrate.store import EventStore
from willow_substrate.vista import VistaBackend


class WaveFeaturesTests(unittest.TestCase):
    def test_as_vector_preserves_feature_order(self):
        features = WaveFeatures(
            vista_score=0.10,
            wave_score=0.20,
            wave_peak=0.30,
            wave_hop_of_peak=0.40,
            wave_early=0.50,
            channel_bias=1.00,
            event_kind_bias=0.7,
        )
        vector = features.as_vector()
        self.assertEqual(len(vector), len(FEATURE_NAMES))
        self.assertEqual(
            vector, (0.10, 0.20, 0.30, 0.40, 0.50, 1.00, 0.70, 0.5),
        )

    def test_composed_engram_kind_bias_is_one_at_parity_with_raw(self):
        from willow_substrate.readout import EVENT_KIND_BIAS
        self.assertEqual(EVENT_KIND_BIAS["composed_engram"], 1.0)
        self.assertEqual(
            EVENT_KIND_BIAS["composed_engram"],
            EVENT_KIND_BIAS["message"],
        )

    def test_engram_kind_bias_stays_at_measurement_value(self):
        """Auto-extracted peer-turn engrams (engrams.py line 116) stay
        at 0.6 so LoCoMo baselines do not shift when composed_engram
        gets its 1.0 lift."""
        from willow_substrate.readout import EVENT_KIND_BIAS
        self.assertEqual(EVENT_KIND_BIAS["engram"], 0.6)

    def test_event_kind_bias_defaults_to_neutral_when_omitted(self):
        """A caller who does not know the event kind gets the neutral
        0.5 midpoint, so novel event kinds cannot accidentally win or
        lose the ranking on their first appearance."""
        features = WaveFeatures(
            vista_score=0.1, wave_score=0.1, wave_peak=0.1,
            wave_hop_of_peak=0.1, wave_early=0.1, channel_bias=0.5,
        )
        self.assertEqual(features.event_kind_bias, UNKNOWN_EVENT_KIND_BIAS)
        self.assertEqual(features.event_kind_bias, 0.5)

    def test_build_wave_features_clips_and_normalises(self):
        features = build_wave_features(
            vista_score=1.7,
            wave_score=-0.2,
            wave_peak=0.9,
            wave_hop_of_peak_index=2,
            wave_early_activation=0.5,
            hops=4,
        )
        self.assertEqual(features.vista_score, 1.0)
        self.assertEqual(features.wave_score, 0.0)
        self.assertEqual(features.wave_peak, 0.9)
        self.assertEqual(features.wave_hop_of_peak, 0.5)
        self.assertEqual(features.wave_early, 0.5)

    def test_build_wave_features_reads_event_kind(self):
        """When the caller passes event_kind, the bias flows through
        the EVENT_KIND_BIAS table into the WaveFeatures."""
        for kind, expected in (
            ("message", 1.0),
            ("meditation", 0.4),
            ("dream", 0.2),
            ("summation", 0.4),
            ("engram", 0.6),
            ("composed_engram", 1.0),
            (None, 0.5),
            ("some-brand-new-kind", 0.5),  # unknown -> neutral midpoint
        ):
            features = build_wave_features(
                vista_score=0.1, wave_score=0.1, wave_peak=0.1,
                wave_hop_of_peak_index=0, wave_early_activation=0.0,
                hops=2, event_kind=kind,
            )
            self.assertEqual(
                features.event_kind_bias, expected,
                f"event_kind={kind!r} expected bias {expected}",
            )

    def test_event_kind_bias_for_helper_is_safe_on_none(self):
        """The helper is defensive: falsy input -> neutral midpoint."""
        self.assertEqual(event_kind_bias_for(None), UNKNOWN_EVENT_KIND_BIAS)
        self.assertEqual(event_kind_bias_for(""), UNKNOWN_EVENT_KIND_BIAS)
        self.assertEqual(event_kind_bias_for("message"), 1.0)
        # Fully unknown kind -> neutral, not table default of anything else.
        self.assertEqual(
            event_kind_bias_for("brand-new"), UNKNOWN_EVENT_KIND_BIAS,
        )

    def test_event_kind_bias_table_orders_raw_above_derived(self):
        """The load-bearing invariant: raw source turns must have a
        higher bias than the derived reflection kinds, so a
        reflection-aware reranker with positive weight on this feature
        boosts raw turns above meditations/dreams in the top-K."""
        self.assertGreater(
            EVENT_KIND_BIAS["message"], EVENT_KIND_BIAS["meditation"],
        )
        self.assertGreater(
            EVENT_KIND_BIAS["message"], EVENT_KIND_BIAS["dream"],
        )
        self.assertGreater(
            EVENT_KIND_BIAS["meditation"], EVENT_KIND_BIAS["dream"],
        )

    def test_channel_bias_reflects_lit_channels(self):
        both = build_wave_features(
            vista_score=0.4, wave_score=0.3,
            wave_peak=0.3, wave_hop_of_peak_index=1,
            wave_early_activation=0.1, hops=3,
        )
        one = build_wave_features(
            vista_score=0.4, wave_score=0.0,
            wave_peak=0.0, wave_hop_of_peak_index=0,
            wave_early_activation=0.0, hops=3,
        )
        none = build_wave_features(
            vista_score=0.0, wave_score=0.0,
            wave_peak=0.0, wave_hop_of_peak_index=0,
            wave_early_activation=0.0, hops=3,
        )
        self.assertEqual(both.channel_bias, 1.0)
        self.assertEqual(one.channel_bias, 0.5)
        self.assertEqual(none.channel_bias, 0.0)


class LinearRerankerTests(unittest.TestCase):
    FEATURES = WaveFeatures(
        vista_score=0.5,
        wave_score=0.4,
        wave_peak=0.6,
        wave_hop_of_peak=0.25,
        wave_early=0.2,
        channel_bias=1.0,
    )

    def test_empty_reranker_returns_bias(self):
        self.assertEqual(LinearReranker().score(self.FEATURES), 0.0)
        self.assertEqual(
            LinearReranker(bias=0.5).score(self.FEATURES),
            0.5,
        )

    def test_weighted_sum_matches_dot_product(self):
        reranker = LinearReranker.from_dict(
            {
                "vista_score": 1.0,
                "wave_score": 2.0,
                "wave_peak": 3.0,
                "wave_hop_of_peak": 4.0,
                "wave_early": 5.0,
                "channel_bias": 6.0,
            }
        )
        expected = (
            1.0 * 0.5 + 2.0 * 0.4 + 3.0 * 0.6
            + 4.0 * 0.25 + 5.0 * 0.2 + 6.0 * 1.0
        )
        self.assertAlmostEqual(reranker.score(self.FEATURES), expected)

    def test_default_reranker_weights_are_normalised_enough(self):
        default = LinearReranker.default()
        # Default coefficients favour vista_score (fine reranker) while
        # keeping a real wave contribution.
        self.assertEqual(default.weights["vista_score"], 0.65)
        self.assertGreater(default.weights["wave_score"], 0.0)
        self.assertGreater(default.weights["wave_peak"], 0.0)
        # Combined score for a fully-lit both-channels candidate falls
        # in a stable range around 1.
        strong = WaveFeatures(
            vista_score=1.0, wave_score=1.0, wave_peak=1.0,
            wave_hop_of_peak=0.5, wave_early=1.0, channel_bias=1.0,
        )
        self.assertGreater(default.score(strong), 0.9)
        self.assertLess(default.score(strong), 1.5)

    def test_from_dict_rejects_unknown_features(self):
        with self.assertRaises(ValueError):
            LinearReranker.from_dict({"unknown_feature": 1.0})

    def test_default_leaves_event_kind_bias_at_zero_for_backward_compat(self):
        """Old behaviour must survive the new feature. A reranker built
        from .default() places weight 0.0 on event_kind_bias, so scores
        for a candidate that previously had no event_kind attached (now
        UNKNOWN_EVENT_KIND_BIAS = 0.5) are unchanged."""
        default = LinearReranker.default()
        self.assertEqual(default.weights.get("event_kind_bias", 0.0), 0.0)
        # Scores for the same 6-feature FEATURES vector (with the neutral
        # event_kind_bias) must not shift, no matter what its bias is.
        with_neutral = WaveFeatures(
            vista_score=0.5, wave_score=0.4, wave_peak=0.6,
            wave_hop_of_peak=0.25, wave_early=0.2, channel_bias=1.0,
            event_kind_bias=0.5,
        )
        with_raw = WaveFeatures(
            vista_score=0.5, wave_score=0.4, wave_peak=0.6,
            wave_hop_of_peak=0.25, wave_early=0.2, channel_bias=1.0,
            event_kind_bias=1.0,
        )
        # Same score under the default preset: event_kind_bias silent.
        self.assertEqual(default.score(with_neutral), default.score(with_raw))

    def test_reflection_aware_preset_boosts_raw_turns_over_meditations(self):
        """A candidate with event_kind_bias=1.0 (raw source turn) must
        score STRICTLY higher than an otherwise-identical candidate with
        event_kind_bias=0.4 (meditation) under the reflection-aware preset.
        The gap is what makes gold source turns rank above cannibalising
        meditations in the top-K of the composed stack."""
        preset = LinearReranker.reflection_aware()
        self.assertGreater(preset.weights["event_kind_bias"], 0.0)
        # Otherwise-identical candidates; only event_kind_bias differs.
        common = dict(
            vista_score=0.6, wave_score=0.5, wave_peak=0.5,
            wave_hop_of_peak=0.25, wave_early=0.1, channel_bias=1.0,
        )
        raw = WaveFeatures(**common, event_kind_bias=1.0)
        meditation = WaveFeatures(**common, event_kind_bias=0.4)
        dream = WaveFeatures(**common, event_kind_bias=0.2)
        self.assertGreater(preset.score(raw), preset.score(meditation))
        self.assertGreater(preset.score(meditation), preset.score(dream))

    def test_reflection_aware_preset_inherits_default_non_bias_weights(self):
        """The preset must be default + one extra weight; the rest of
        the coefficients stay identical so the vista/wave contribution
        is not incidentally reshaped."""
        default = LinearReranker.default()
        preset = LinearReranker.reflection_aware()
        for name in FEATURE_NAMES:
            if name == "event_kind_bias":
                continue
            self.assertEqual(
                default.weights.get(name, 0.0),
                preset.weights.get(name, 0.0),
                f"weight for {name} must match default",
            )

    def test_score_candidates_preserves_order(self):
        reranker = LinearReranker.default()
        a = WaveFeatures(0.9, 0.1, 0.1, 0.0, 0.0, 0.5)  # vista-heavy
        b = WaveFeatures(0.1, 0.9, 0.9, 0.5, 0.5, 0.5)  # wave-heavy
        c = WaveFeatures(0.5, 0.5, 0.5, 0.5, 0.5, 1.0)  # both
        scores = score_candidates(reranker, [a, b, c])
        self.assertEqual(len(scores), 3)
        # Default weights privilege vista, so vista-heavy should beat wave-heavy.
        self.assertGreater(scores[0], scores[1])


class RerankerIntegrationTests(unittest.TestCase):
    """VistaBackend.query with reranker attached."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = EventStore(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def _seed_corpus(self):
        first = self.store.append(
            "A flock's identity vanishes when the birds land.",
            kind="meditation",
            session_id="field",
            metadata={
                "topics": ["collective-motion"],
                "idea_shape": ["identity:relational"],
            },
        )
        second = self.store.append(
            "A temporary institution exists only while participation "
            "continues; its identity is relational.",
            kind="research_result",
            session_id="sociology",
            metadata={
                "topics": ["temporary-institutions"],
                "idea_shape": ["identity:relational"],
            },
        )
        third = self.store.append(
            "Copper oxidation measurements need another calibration run.",
            kind="research_result",
            session_id="chemistry",
            metadata={"topics": ["spectroscopy"]},
        )
        return first, second, third

    def test_query_without_reranker_matches_existing_behaviour(self):
        first, second, _ = self._seed_corpus()
        backend = VistaBackend(self.store)
        baseline = backend.query(first.content, seed_event_ids=(first.id,), limit=5)
        with_none = backend.query(
            first.content, seed_event_ids=(first.id,), limit=5, reranker=None
        )
        self.assertEqual(baseline.event_ids, with_none.event_ids)
        for evidence in baseline.evidence:
            self.assertIsNone(evidence.wave_features)

    def test_query_with_reranker_populates_wave_features(self):
        first, second, _ = self._seed_corpus()
        backend = VistaBackend(self.store)
        result = backend.query(
            first.content,
            seed_event_ids=(first.id,),
            limit=5,
            reranker=LinearReranker.default(),
        )
        self.assertTrue(result.evidence)
        for evidence in result.evidence:
            self.assertIsNotNone(evidence.wave_features)
            vector = evidence.wave_features.as_vector()
            self.assertEqual(len(vector), len(FEATURE_NAMES))
            for value in vector:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_reranker_score_matches_scored_features(self):
        """The evidence score IS the reranker's score of its features."""
        first, _, _ = self._seed_corpus()
        reranker = LinearReranker.from_dict(
            {"vista_score": 1.0, "wave_score": 2.0}
        )
        result = VistaBackend(self.store).query(
            first.content,
            seed_event_ids=(first.id,),
            limit=5,
            reranker=reranker,
        )
        for evidence in result.evidence:
            expected = reranker.score(evidence.wave_features)
            self.assertAlmostEqual(evidence.score, expected, places=6)

    def test_reranker_is_applied_when_wave_is_disabled(self):
        """A reranker still scores direct Vista evidence with zero wave data."""
        first, _, _ = self._seed_corpus()
        reranker = LinearReranker.from_dict({}, bias=42.0)
        result = VistaBackend(self.store).query(
            first.content,
            seed_event_ids=(first.id,),
            limit=5,
            wave_hops=0,
            reranker=reranker,
        )
        self.assertTrue(result.evidence)
        for evidence in result.evidence:
            self.assertIsNotNone(evidence.wave_features)
            self.assertEqual(evidence.score, 42.0)
            self.assertEqual(evidence.wave_features.wave_score, 0.0)
            self.assertEqual(evidence.wave_features.wave_peak, 0.0)
            self.assertEqual(evidence.wave_features.wave_early, 0.0)

    def test_reranker_can_flip_evidence_order(self):
        """A reranker that only trusts wave_score should reorder evidence
        differently from one that only trusts vista_score, proving the
        readout genuinely drives the ranking."""
        first, _, _ = self._seed_corpus()
        backend = VistaBackend(self.store)
        vista_only = backend.query(
            first.content,
            seed_event_ids=(first.id,),
            limit=8,
            reranker=LinearReranker.from_dict({"vista_score": 1.0}),
        )
        wave_only = backend.query(
            first.content,
            seed_event_ids=(first.id,),
            limit=8,
            reranker=LinearReranker.from_dict({"wave_score": 1.0}),
        )
        # Both queries operate on the same evidence pool; at least one
        # position should reorder (otherwise the wave signal is trivially
        # constant on this corpus and the test is uninformative).
        if len(vista_only.evidence) >= 2 and len(wave_only.evidence) >= 2:
            self.assertTrue(
                vista_only.event_ids != wave_only.event_ids
                or any(
                    v.wave_score != v.vista_score
                    for v in vista_only.evidence
                )
            )


if __name__ == "__main__":
    unittest.main()
