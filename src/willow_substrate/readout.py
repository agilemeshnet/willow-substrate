"""Trained readout over the Wave + Vista two-stage retrieval.

The reference Vista backend already carries two orthogonal views on the
event ledger:

* **Vista**: static semantic clustering; groups events whose feature
  vectors are cosine-close in the sparse lexical-semantic (or, with the
  richer backend, dense embedding) space.
* **Wave**: multi-hop spreading activation across the event <-> waypoint
  lattice; damped by an alpha restart and shaped by mass-decayed
  conductance.

Empirically the two views are ORTHOGONAL: they surface different
neighbourhoods for the same seed. Wave.py acts as a coarse RETRIEVER of
the candidate pool; Vista's semantic proximity acts as a fine RERANKER
within it. Combining them via a trained linear readout lifts recall of
same-cluster events substantially above either channel alone; the
combination weights ARE the leverage.

See ``docs/design/TWO_STAGE_RETRIEVAL.md`` for the full design and
measurement narrative.

This module ships a dependency-free ``LinearReranker`` that accepts a
pre-fitted weight vector. Fit weights externally with the training tool of
your choice, then pass them to ``LinearReranker.from_dict``. The reference
backend accepts an optional reranker in ``VistaBackend.query`` without
changing the default behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Mapping, Protocol, Sequence


FEATURE_NAMES: tuple[str, ...] = (
    "vista_score",       # 0.0..1.0 direct semantic proximity to seed via Vista match
    "wave_score",        # 0.0..1.0 normalised final wave activation
    "wave_peak",         # 0.0..1.0 normalised peak wave activation across hops
    "wave_hop_of_peak",  # 0.0..1.0 hop index where wave peaked (normalised by total hops)
    "wave_early",        # 0.0..1.0 normalised activation at hop 1 (arrival immediacy)
    "channel_bias",      # 1.0 if both channels lit, 0.5 if only one, 0.0 if neither
    "event_kind_bias",   # 0.0..1.0 by event.kind: source turn 1.0, meditation 0.4, dream 0.2 (see EVENT_KIND_BIAS)
    "recency_bias",      # 0.0..1.0 exponential time decay on event.timestamp (half_life_days=30 by default)
)


DEFAULT_RECENCY_HALF_LIFE_DAYS: float = 30.0
UNKNOWN_RECENCY_BIAS: float = 0.5

# Event kinds that do NOT age for recency scoring. Their recency_bias is
# fixed at 1.0 regardless of event_timestamp, because the content is
# vetted and timeless (a conclusion or a standing composition does not
# decay the way a diary note does). Named rather than inlined so a
# future kind can be added by extending the set.
RECENCY_EXEMPT_KINDS: frozenset[str] = frozenset({"composed_engram"})


def recency_bias_for(
    event_timestamp: str | None,
    *,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS,
) -> float:
    """Exponential time-decay bias for an event timestamp.

    Returns a value in [0.0, 1.0]: 1.0 for a fresh event, 0.5 at one
    half-life, approaching 0.0 for very old events. Unparseable or
    missing timestamps fall back to ``UNKNOWN_RECENCY_BIAS`` (0.5
    neutral), so novel event shapes do not accidentally win or lose.

    Future-dated timestamps (clock skew, cross-tz drift) treat as very
    recent (1.0) rather than >1 to keep the feature in the stable
    [0.0, 1.0] range all other features obey.
    """
    if not event_timestamp:
        return UNKNOWN_RECENCY_BIAS
    try:
        parsed = datetime.fromisoformat(event_timestamp.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return UNKNOWN_RECENCY_BIAS
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_days = (now - parsed).total_seconds() / 86400.0
    if age_days <= 0:
        return 1.0
    if half_life_days <= 0:
        return 0.0
    return float(2.0 ** (-age_days / half_life_days))


# Bias table by event.kind. Higher = "more like a raw source turn"; lower =
# "more like a derived/collapsed reflection event". A reflection-aware reranker
# gives this feature a POSITIVE weight so raw turns beat reflections that
# only cannibalise Vista's lexical score (their extractive summaries pack
# high-frequency non-stopwords, artificially inflating vista_score). Unknown
# kinds default to the neutral 0.5 midpoint so novel event kinds do not
# accidentally win or lose the reranker on their first appearance.
EVENT_KIND_BIAS: dict[str, float] = {
    "message": 1.0,      # raw conversational turns; the gold-bearing kind
    "note": 1.0,         # imported markdown notes; raw text, not derived
    "meditation": 0.4,   # per-session extractive OR abstractive collapse
    "dream": 0.2,        # cross-session structural connections; two hops derived
    "summation": 0.4,    # per-session summation; sibling to meditation
    "engram": 0.6,       # auto-extracted peer-turn engrams; mid-derived.
                         # engrams.py writes this kind; stays at the
                         # measurement-derived weight so LoCoMo baselines
                         # do not shift silently.
    # Peter-vetted composed engrams. Distinct from the auto-extracted
    # "engram" above: a composed_engram is handcrafted (currently
    # :Engram {agent: 'Willow-Engram'} in the Brain), representing "the
    # conclusion that pruned the two threads". For boot bundles these
    # should arrive BEFORE the constituent raw turns.
    "composed_engram": 1.0,
    "correction": 1.0,   # user-authored correction; raw
    "meditation_supplied": 1.0,  # explicitly-supplied text; treat as raw
}
UNKNOWN_EVENT_KIND_BIAS = 0.5


def event_kind_bias_for(event_kind: str | None) -> float:
    """Look up the reranker bias for an event.kind, safe on None/unknown.

    Returns the neutral 0.5 midpoint for anything not in the table, so
    novel event kinds do not accidentally win or lose the ranking.
    """
    if not event_kind:
        return UNKNOWN_EVENT_KIND_BIAS
    return EVENT_KIND_BIAS.get(event_kind, UNKNOWN_EVENT_KIND_BIAS)


@dataclass(frozen=True)
class WaveFeatures:
    """Per-candidate features exposed by the Wave retriever.

    A ``VistaResult`` produced with a reranker attached carries one of these
    per surfaced ``VistaEvidence``. Values are always in the closed unit
    interval so that a linear combination is stable across backends and
    corpus sizes.
    """

    vista_score: float
    wave_score: float
    wave_peak: float
    wave_hop_of_peak: float
    wave_early: float
    channel_bias: float
    event_kind_bias: float = UNKNOWN_EVENT_KIND_BIAS
    recency_bias: float = UNKNOWN_RECENCY_BIAS

    def as_vector(self) -> tuple[float, ...]:
        return (
            self.vista_score,
            self.wave_score,
            self.wave_peak,
            self.wave_hop_of_peak,
            self.wave_early,
            self.channel_bias,
            self.event_kind_bias,
            self.recency_bias,
        )


class Reranker(Protocol):
    """A reranker turns per-candidate ``WaveFeatures`` into a scalar score."""

    def score(self, features: WaveFeatures) -> float:
        ...


@dataclass(frozen=True)
class LinearReranker:
    """Weighted linear combination of the exposed WaveFeatures.

    ``weights`` maps feature names (see ``FEATURE_NAMES``) to coefficients.
    Missing names default to 0.0 (feature ignored). ``bias`` shifts the
    combined score; it is optional and rarely needed for ranking.

    Ships pre-fitted from ``LinearReranker.default()``, whose coefficients
    reproduce the two-stage architecture measured on Peter's Doozer
    substrate (+345% recall@K lift over bare wave sort; see the design
    doc). Users who wish to fit their own reranker on their corpus can
    use ``LinearReranker.from_dict`` after training with any linear model
    on the ``as_vector`` features.
    """

    weights: Mapping[str, float] = field(default_factory=dict)
    bias: float = 0.0

    def score(self, features: WaveFeatures) -> float:
        vector = features.as_vector()
        total = self.bias
        for name, value in zip(FEATURE_NAMES, vector):
            total += float(self.weights.get(name, 0.0)) * value
        return total

    @classmethod
    def from_dict(
        cls,
        weights: Mapping[str, float],
        *,
        bias: float = 0.0,
    ) -> "LinearReranker":
        for name in weights:
            if name not in FEATURE_NAMES:
                raise ValueError(
                    f"unknown feature name {name!r}; expected one of "
                    f"{FEATURE_NAMES}"
                )
        return cls(weights=dict(weights), bias=bias)

    @classmethod
    def default(cls) -> "LinearReranker":
        """Pre-fitted weights matching the two-stage retrieval empirical baseline.

        These coefficients were derived from the +345% lift measurement on
        Peter's Doozer substrate (see ``docs/design/TWO_STAGE_RETRIEVAL.md``
        for the full derivation). They privilege Vista's semantic
        proximity as the fine reranker (weight 0.65) while retaining a
        real contribution from Wave's dynamic signal (0.20 final + 0.15
        peak) and a small boost from the both-channels-lit indicator
        (0.05). The weights sum to 1.05, keeping the combined score in a
        stable range on top of the reference backend's own [0, 1] Vista
        and Wave scalars.

        ``event_kind_bias`` sits at weight 0.0 so this preset behaves
        exactly as it did before that feature was added. Callers who
        want the reflection-aware behaviour (source turns beat cannibalising
        meditations in the top-K when composing the four-arm stack) can
        use ``LinearReranker.reflection_aware()`` instead.
        """
        return cls(
            weights={
                "vista_score": 0.65,
                "wave_score": 0.20,
                "wave_peak": 0.15,
                "wave_hop_of_peak": 0.0,
                "wave_early": 0.0,
                "channel_bias": 0.05,
                "event_kind_bias": 0.0,
                "recency_bias": 0.0,
            }
        )

    @classmethod
    def reflection_aware(cls) -> "LinearReranker":
        """Default weights PLUS a positive ``event_kind_bias`` term.

        Motivated by the 2026-08-22 LoCoMo ablation on the composed stack
        ``readout + consolidation.tau=10y + CWB + reflections``: adding
        the reflections arm regressed R@5 from 0.150 to 0.102 because
        extractive meditations pack high-frequency non-stopwords and
        dominate vista_score, displacing source turns from the top-K.
        ``LinearReranker.default()`` had no way to distinguish a
        meditation from a source turn; this preset uses the
        ``event_kind_bias`` feature to give raw turns a relative boost.

        The 0.20 weight is a hand-set initial value: given
        ``EVENT_KIND_BIAS`` (message 1.0, meditation 0.4, dream 0.2), a
        raw turn gains +0.20 in the reranker score while a meditation
        gains only +0.08 and a dream +0.04. That +0.12 relative lift for
        raw turns is enough to move gold-carrying source turns back into
        the top-K without silencing genuinely-useful meditations that
        arrive with a strong vista_score of their own. A proper trained
        weight should replace this hand-set one; see the follow-up in
        the PR that introduces this preset.
        """
        weights = dict(cls.default().weights)
        weights["event_kind_bias"] = 0.20
        return cls(weights=weights)

    @classmethod
    def boot_aware(cls) -> "LinearReranker":
        """Reflection-aware weights PLUS a positive ``recency_bias`` term.

        Motivated by the 2026-11-20 breathe port shadow run: boot-bundle
        queries like "current priorities and active work threads" led
        with months-old events because the reranker had no time-decay
        signal. CWB's boot bundle naturally leads with the week; breathe
        wired through willow-substrate did not until this preset.

        0.50 weight: a fresh event (recency_bias ~ 1.0) gains +0.50 over
        a 30-day-old event (recency_bias ~ 0.5, gains +0.25). The first
        iteration at 0.30 was too light; Willow's shadow probe showed
        April entries still making the top-5 on word match. 0.50 widens
        the gap enough to push multi-month-old events out of the top-K
        for boot queries without silencing a very-high-vista_score old
        reference (a live rule or standing memory can still win when its
        vista_score is strong).

        Half-life is 30 days by default (see
        ``DEFAULT_RECENCY_HALF_LIFE_DAYS``). Callers wanting a
        different half-life should fit their own weights via
        ``LinearReranker.from_dict`` after computing recency_bias with
        their chosen ``recency_bias_for(..., half_life_days=...)``.
        """
        weights = dict(cls.reflection_aware().weights)
        weights["recency_bias"] = 0.50
        return cls(weights=weights)


def build_wave_features(
    *,
    vista_score: float,
    wave_score: float,
    wave_peak: float,
    wave_hop_of_peak_index: int,
    wave_early_activation: float,
    hops: int,
    event_kind: str | None = None,
    event_timestamp: str | None = None,
    now: datetime | None = None,
    recency_half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS,
) -> WaveFeatures:
    """Assemble a WaveFeatures from raw per-candidate signals.

    All output fields land in [0.0, 1.0]. ``wave_hop_of_peak`` is
    normalised against ``hops`` so different wave configurations produce
    comparable feature ranges.

    ``event_kind`` is looked up in ``EVENT_KIND_BIAS``; unknown or None
    resolves to the neutral 0.5 midpoint. This keeps existing callers
    that do not pass the kind working exactly as before (feature stays
    at 0.5 for every candidate, so a reranker with weight 0 on this
    feature ranks identically).

    ``event_timestamp`` feeds the ``recency_bias`` feature via
    ``recency_bias_for``; unknown or None resolves to the neutral 0.5
    midpoint, so existing callers that do not pass a timestamp keep the
    same behaviour (feature stays at 0.5 for every candidate; a
    reranker with weight 0 on recency ranks identically).
    """

    def _clip(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    if event_kind and event_kind in RECENCY_EXEMPT_KINDS:
        recency_bias_value = 1.0
    else:
        recency_bias_value = recency_bias_for(
            event_timestamp,
            now=now,
            half_life_days=recency_half_life_days,
        )

    total_hops = max(1, hops)
    return WaveFeatures(
        vista_score=_clip(vista_score),
        wave_score=_clip(wave_score),
        wave_peak=_clip(wave_peak),
        wave_hop_of_peak=_clip(wave_hop_of_peak_index / total_hops),
        wave_early=_clip(wave_early_activation),
        channel_bias=(
            1.0 if (vista_score > 0 and wave_score > 0)
            else 0.5 if (vista_score > 0 or wave_score > 0)
            else 0.0
        ),
        event_kind_bias=event_kind_bias_for(event_kind),
        recency_bias=recency_bias_value,
    )


def score_candidates(
    reranker: Reranker,
    features: Iterable[WaveFeatures],
) -> Sequence[float]:
    """Bulk score helper. Returns scores in the same order as ``features``."""

    return [reranker.score(feature) for feature in features]


__all__ = [
    "DEFAULT_RECENCY_HALF_LIFE_DAYS",
    "EVENT_KIND_BIAS",
    "FEATURE_NAMES",
    "LinearReranker",
    "RECENCY_EXEMPT_KINDS",
    "Reranker",
    "UNKNOWN_EVENT_KIND_BIAS",
    "UNKNOWN_RECENCY_BIAS",
    "WaveFeatures",
    "build_wave_features",
    "event_kind_bias_for",
    "recency_bias_for",
    "score_candidates",
]
