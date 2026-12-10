"""Tests for the recency_bias feature in readout.py.

Verifies:
- recency_bias_for exponential decay and edge cases (missing, bad parse, future, zero half-life).
- WaveFeatures carries recency_bias and as_vector exposes it in position 7 (0-indexed).
- FEATURE_NAMES includes recency_bias at position 7.
- LinearReranker.default() keeps recency_bias at 0.0 (backwards-compat).
- LinearReranker.reflection_aware() keeps recency_bias at 0.0 (backwards-compat).
- LinearReranker.boot_aware() includes positive recency_bias weight.
- build_wave_features accepts event_timestamp and propagates through.
- Boot_aware ranks a fresh event above an old event when other features match.
"""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from willow_substrate.readout import (
    DEFAULT_RECENCY_HALF_LIFE_DAYS,
    FEATURE_NAMES,
    LinearReranker,
    UNKNOWN_RECENCY_BIAS,
    WaveFeatures,
    build_wave_features,
    recency_bias_for,
)


class ReadoutRecencyTests(unittest.TestCase):

    # ---- recency_bias_for -----------------------------------------------------

    def test_recency_bias_fresh_event_is_one(self):
        now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        ts = now.isoformat()
        assert recency_bias_for(ts, now=now) == 1.0

    def test_recency_bias_at_half_life_is_half(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        ts = (now - timedelta(days=DEFAULT_RECENCY_HALF_LIFE_DAYS)).isoformat()
        result = recency_bias_for(ts, now=now)
        assert abs(result - 0.5) < 1e-6

    def test_recency_bias_old_event_approaches_zero(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        ts = (now - timedelta(days=300)).isoformat()
        result = recency_bias_for(ts, now=now)
        assert 0.0 < result < 0.01

    def test_recency_bias_missing_timestamp_is_neutral(self):
        assert recency_bias_for(None) == UNKNOWN_RECENCY_BIAS
        assert recency_bias_for("") == UNKNOWN_RECENCY_BIAS

    def test_recency_bias_unparseable_is_neutral(self):
        assert recency_bias_for("not-a-timestamp") == UNKNOWN_RECENCY_BIAS

    def test_recency_bias_future_timestamp_is_one(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        ts = (now + timedelta(days=5)).isoformat()
        assert recency_bias_for(ts, now=now) == 1.0

    def test_recency_bias_zero_half_life_returns_zero(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        ts = (now - timedelta(days=1)).isoformat()
        assert recency_bias_for(ts, now=now, half_life_days=0) == 0.0

    def test_recency_bias_naive_timestamp_treated_as_utc(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        ts = "2026-11-19T12:00:00"
        result = recency_bias_for(ts, now=now)
        assert 0.9 < result < 1.0

    def test_recency_bias_z_suffix_handled(self):
        now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        ts = "2026-11-20T06:00:00Z"
        result = recency_bias_for(ts, now=now)
        assert 0.9 < result <= 1.0

    # ---- FEATURE_NAMES + WaveFeatures ----------------------------------------

    def test_feature_names_includes_recency_bias_at_position_7(self):
        assert FEATURE_NAMES[7] == "recency_bias"
        assert len(FEATURE_NAMES) == 8

    def test_wavefeatures_default_recency_is_neutral(self):
        wf = WaveFeatures(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak=0.5,
            wave_early=0.5,
            channel_bias=0.5,
        )
        assert wf.recency_bias == UNKNOWN_RECENCY_BIAS

    def test_wavefeatures_as_vector_length_matches_feature_names(self):
        wf = WaveFeatures(
            vista_score=0.1,
            wave_score=0.2,
            wave_peak=0.3,
            wave_hop_of_peak=0.4,
            wave_early=0.5,
            channel_bias=0.6,
            event_kind_bias=0.7,
            recency_bias=0.8,
        )
        vec = wf.as_vector()
        assert len(vec) == len(FEATURE_NAMES)
        assert vec[7] == 0.8

    # ---- Presets -------------------------------------------------------------

    def test_default_preset_keeps_recency_at_zero(self):
        r = LinearReranker.default()
        assert r.weights["recency_bias"] == 0.0

    def test_reflection_aware_preset_keeps_recency_at_zero(self):
        r = LinearReranker.reflection_aware()
        assert r.weights["recency_bias"] == 0.0
        assert r.weights["event_kind_bias"] == 0.20

    def test_boot_aware_preset_adds_recency_weight(self):
        r = LinearReranker.boot_aware()
        assert r.weights["recency_bias"] == 0.50
        assert r.weights["event_kind_bias"] == 0.20
        assert r.weights["vista_score"] == 0.65

    # ---- build_wave_features propagation -------------------------------------

    def test_build_wave_features_propagates_timestamp(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        fresh_ts = now.isoformat()
        wf = build_wave_features(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak_index=0,
            wave_early_activation=0.5,
            hops=4,
            event_timestamp=fresh_ts,
            now=now,
        )
        assert wf.recency_bias == 1.0

    def test_build_wave_features_missing_timestamp_is_neutral(self):
        wf = build_wave_features(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak_index=0,
            wave_early_activation=0.5,
            hops=4,
        )
        assert wf.recency_bias == UNKNOWN_RECENCY_BIAS

    # ---- Boot-aware ranks fresh above old -----------------------------------

    def test_boot_aware_ranks_fresh_above_old(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        fresh = build_wave_features(
            vista_score=0.6,
            wave_score=0.4,
            wave_peak=0.4,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="message",
            event_timestamp=now.isoformat(),
            now=now,
        )
        old = build_wave_features(
            vista_score=0.6,
            wave_score=0.4,
            wave_peak=0.4,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="message",
            event_timestamp=(now - timedelta(days=90)).isoformat(),
            now=now,
        )
        r = LinearReranker.boot_aware()
        assert r.score(fresh) > r.score(old)

    def test_composed_engram_recency_is_fixed_at_one_regardless_of_age(self):
        """A composed_engram event is a vetted conclusion; it does not age.

        Willow's 2026-11-20 follow-up on the "spatial in temporal out ledger
        catches it" tie: the fresh note was winning on recency over an old
        composed engram even though the engram should carry the conclusion.
        Fix is a kind-gated short-circuit on recency_bias.
        """
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)

        very_old = (now - timedelta(days=365)).isoformat()
        wf_old_engram = build_wave_features(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="composed_engram",
            event_timestamp=very_old,
            now=now,
        )
        assert wf_old_engram.recency_bias == 1.0

    def test_composed_engram_beats_fresh_note_on_boot_aware_tie(self):
        """Boot_aware preset: a one-year-old composed engram tied on
        vista/wave with a fresh note gets exempt recency_bias=1.0; the
        note gets 1.0 too for being fresh. event_kind_bias is equal (both
        1.0). Scores are equal in feature-space; see
        test_composed_engram_strictly_beats_fresh_note_through_hybrid for
        the strict-order contract that the fused-top rerank provides.
        """
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)

        very_old = (now - timedelta(days=365)).isoformat()
        engram = build_wave_features(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="composed_engram",
            event_timestamp=very_old,
            now=now,
        )
        fresh_note = build_wave_features(
            vista_score=0.5,
            wave_score=0.5,
            wave_peak=0.5,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="note",
            event_timestamp=now.isoformat(),
            now=now,
        )
        r = LinearReranker.boot_aware()
        assert r.score(engram) >= r.score(fresh_note)

    def test_note_still_ages_in_boot_aware(self):
        """Sanity: ordinary notes (not exempt) still age."""
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        fresh = build_wave_features(
            vista_score=0.5, wave_score=0.5, wave_peak=0.5,
            wave_hop_of_peak_index=1, wave_early_activation=0.3, hops=4,
            event_kind="note", event_timestamp=now.isoformat(), now=now,
        )
        old = build_wave_features(
            vista_score=0.5, wave_score=0.5, wave_peak=0.5,
            wave_hop_of_peak_index=1, wave_early_activation=0.3, hops=4,
            event_kind="note",
            event_timestamp=(now - timedelta(days=180)).isoformat(),
            now=now,
        )
        assert fresh.recency_bias > old.recency_bias

    def test_default_preset_insensitive_to_recency(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        fresh = build_wave_features(
            vista_score=0.6,
            wave_score=0.4,
            wave_peak=0.4,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="message",
            event_timestamp=now.isoformat(),
            now=now,
        )
        old = build_wave_features(
            vista_score=0.6,
            wave_score=0.4,
            wave_peak=0.4,
            wave_hop_of_peak_index=1,
            wave_early_activation=0.3,
            hops=4,
            event_kind="message",
            event_timestamp=(now - timedelta(days=90)).isoformat(),
            now=now,
        )
        r = LinearReranker.default()
        assert r.score(fresh) == r.score(old)
