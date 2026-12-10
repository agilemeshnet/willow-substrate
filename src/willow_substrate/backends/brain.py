"""Brain-backed, read-only EventStore for willow-substrate.

Exposes the Willow Brain (Neo4j via GraphClient at the firewall) under
the same read-side surface as ``EventStore`` so ``HybridRecallBackend``,
``VistaBackend``, and the readout run over the Brain unchanged. No
persisted copy; per-process in-memory cache rebuilt at construction.

The write path is unavailable. ``append``, ``append_idempotent``, and
``correct`` raise ``ReadOnlyBrainError``. ``verify`` returns a no-op
success because the Brain is authoritative on its own; the hash-chain
verification used by the local SQLite EventStore does not apply.

Brain node mapping (matches AgileMesh/tools/breathe_shadow.py export):

    DiaryEntry    -> Event(kind="note",       content = action + "\\n\\n" + notes, actor = d.agent)
    DawnSummation -> Event(kind="summation",  content = question + "\\n\\n" + meditation, actor = d.agent or "hatch")

Timestamp sort uses ``coalesce(d.ts, toString(d.timestamp), '')`` per
Willow's 2026-11-20 steer. Nodes with neither ``ts`` nor ``timestamp``
are SKIPPED. No invented timestamps on a ledger.

Usage:

    from willow_substrate.backends.brain import BrainEventStore
    from willow_substrate.backends.hybrid import HybridRecallBackend

    gc = GraphClient(agent_id="willow-substrate-reader")
    store = BrainEventStore(gc)
    backend = HybridRecallBackend(store=store, use_boot_aware_readout=True)
    result = backend.query("current priorities", limit=8, wave_hops=4)
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

from willow_substrate.events import Event, EventHit


class ReadOnlyBrainError(RuntimeError):
    """Raised when a write is attempted on a Brain-backed store."""


class GraphClientLike(Protocol):
    """Minimum shape BrainEventStore needs from a Cypher client."""

    def run(self, query: str, parameters: dict | None = None) -> Any: ...


# Default queries, pulled from AgileMesh/tools/breathe_shadow.py so the
# BrainEventStore reads the SAME shape the shadow probe harness reads.
# Reorder, filter, or extend by passing a custom ``queries`` dict.
_ORDER = "coalesce(d.ts, toString(d.timestamp), '')"
_ENGRAM_ORDER = "coalesce(e.ts, toString(e.created), toString(e.timestamp), '')"
DEFAULT_BRAIN_QUERIES: dict[str, str] = {
    "note": f"""MATCH (d:DiaryEntry)
               WHERE d.ts IS NOT NULL OR d.timestamp IS NOT NULL
               RETURN elementId(d) AS eid,
                      coalesce(d.agent, 'unknown') AS actor,
                      coalesce(d.action, '') AS head,
                      coalesce(d.notes, '') AS body,
                      {_ORDER} AS ts
               ORDER BY {_ORDER}""",
    "summation": f"""MATCH (d:DawnSummation)
                    WHERE d.ts IS NOT NULL OR d.timestamp IS NOT NULL
                    RETURN elementId(d) AS eid,
                           coalesce(d.agent, 'hatch') AS actor,
                           coalesce(d.question, '') AS head,
                           coalesce(d.meditation, '') AS body,
                           {_ORDER} AS ts
                    ORDER BY {_ORDER}""",
    # Composed engrams: Peter-vetted conclusions over multiple threads.
    # Filter strictly on agent 'Willow-Engram'; the Brain holds ~6K other
    # transient-attention :Engram nodes that must stay out.
    # Latest-version-per-name: exclude engrams that have a SUPERSEDES
    # relationship pointing INTO them (i.e. a newer version exists).
    # Body concatenates motion_towards + constituents so the conclusion
    # arrives with its thread list; threads themselves live in note / summation.
    # Mapped to kind="composed_engram" (not "engram"), so the EVENT_KIND_BIAS
    # 1.0 lift applies only here. The "engram" kind stays at 0.6 for the
    # auto-extracted peer-turn engrams engrams.py writes.
    # toString() rejects lists on Neo4j 5, so list constituents are joined first.
    "composed_engram": f"""MATCH (e:Engram {{agent: 'Willow-Engram'}})
                 WHERE ({_ENGRAM_ORDER}) <> ''
                   AND NOT EXISTS {{ (newer:Engram)-[:SUPERSEDES]->(e) }}
                 RETURN elementId(e) AS eid,
                        'Willow-Engram' AS actor,
                        coalesce(e.name, '') AS head,
                        CASE
                          WHEN e.constituents IS NULL THEN coalesce(e.motion_towards, '')
                          WHEN e.constituents IS :: LIST<ANY> THEN coalesce(e.motion_towards, '')
                               + '\\n\\nConstituents: '
                               + substring(reduce(s = '', c IN e.constituents | s + ', ' + toString(c)), 2)
                          ELSE coalesce(e.motion_towards, '')
                               + '\\n\\nConstituents: '
                               + toString(e.constituents)
                        END AS body,
                        {_ENGRAM_ORDER} AS ts
                 ORDER BY {_ENGRAM_ORDER}""",
}


def _normalise_timestamp(ts: str) -> str:
    """ISO with at most 6 fractional digits and an explicit offset.

    Matches ``breathe_shadow._norm_ts`` so BrainEventStore sees exactly
    the same shape the parity probe harness expects.
    """
    ts = (ts or "").strip().replace("Z", "+00:00")
    ts = re.sub(r"(\.\d{6})\d+", r"\1", ts)
    if ts and not re.search(r"[+-]\d\d:\d\d$", ts):
        ts += "+00:00"
    return ts


def _event_id_for(brain_eid: str, kind: str) -> str:
    """Stable per-process event id. ``brain-<kind>-<elementId>``.

    Matches the id shape used by the breathe_shadow seed loader so the
    same id resolves the same event whether read from a local shadow
    EventStore or the live Brain.
    """
    return f"brain-{kind}-{brain_eid}"


def _event_hash_for(event_id: str, content: str) -> str:
    """Stable hash for the Event.hash slot.

    The local SQLite EventStore uses a hash chain; BrainEventStore is
    read-only so no chain is maintained. A content-addressable sha256 is
    plenty for any downstream consumer that treats .hash as an opaque
    identity marker.
    """
    return hashlib.sha256(f"{event_id}::{content}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BrainEventStoreConfig:
    """Tweakables for a BrainEventStore construction."""

    queries: dict[str, str] | None = None
    actor_default: str = "brain"
    max_events: int | None = None


class BrainEventStore:
    """Read-only EventStore view over the Willow Brain.

    Takes any object with a ``.run(query, parameters=None)`` Cypher API.
    The real GraphClient lives in ``core.clients.graph_client`` in the
    MSG package; tests pass a fake with the same shape.
    """

    def __init__(
        self,
        graph_client: GraphClientLike,
        *,
        config: BrainEventStoreConfig | None = None,
    ) -> None:
        self.graph_client = graph_client
        self.config = config or BrainEventStoreConfig()
        self._events: list[Event] | None = None
        self._by_id: dict[str, Event] | None = None

    # ---- Lazy load ------------------------------------------------------

    def _populate(self) -> None:
        if self._events is not None:
            return
        collected: list[Event] = []
        queries = self.config.queries or DEFAULT_BRAIN_QUERIES
        for kind, cypher in queries.items():
            try:
                rows = self.graph_client.run(cypher)
            except Exception as exc:
                raise RuntimeError(
                    f"BrainEventStore: Cypher failed for kind {kind!r}: {exc}"
                ) from exc
            for row in rows or ():
                event = self._row_to_event(row, kind=kind)
                if event is not None:
                    collected.append(event)
        collected.sort(key=lambda event: event.timestamp)
        if self.config.max_events is not None:
            collected = collected[-self.config.max_events:]
        sequenced = [
            dataclasses.replace(event, seq=index + 1)
            for index, event in enumerate(collected)
        ]
        self._events = sequenced
        self._by_id = {event.id: event for event in sequenced}

    def _row_to_event(self, row: Any, *, kind: str) -> Event | None:
        """Lift one Cypher row into an Event; return None if unmappable."""
        head = str(row.get("head", "") or "") if hasattr(row, "get") else str(row["head"] or "")
        body = str(row.get("body", "") or "") if hasattr(row, "get") else str(row["body"] or "")
        content = "\n\n".join(part for part in (head, body) if part.strip())
        if not content.strip():
            return None
        ts_raw = row.get("ts") if hasattr(row, "get") else row["ts"]
        if not ts_raw:
            return None
        timestamp = _normalise_timestamp(str(ts_raw))
        eid = row.get("eid") if hasattr(row, "get") else row["eid"]
        if not eid:
            return None
        event_id = _event_id_for(str(eid), kind)
        actor = row.get("actor") if hasattr(row, "get") else row["actor"]
        return Event(
            seq=0,
            id=event_id,
            timestamp=timestamp,
            session_id="brain",
            actor=str(actor or self.config.actor_default),
            kind=kind,
            content=content,
            metadata={"source": "brain", "brain_element_id": str(eid)},
            supersedes=None,
            derived_from=(),
            prev_hash="",
            hash=_event_hash_for(event_id, content),
        )

    # ---- Read surface (parallel to EventStore) --------------------------

    def get(self, event_id: str) -> Event | None:
        self._populate()
        assert self._by_id is not None
        return self._by_id.get(event_id)

    def events(
        self,
        *,
        limit: int = 100,
        session_id: str | None = None,
        exclude_session_id: str | None = None,
        kind: str | None = None,
        active_only: bool = True,
        include_expired: bool = False,
        since: str | None = None,
        ascending: bool = False,
    ) -> list[Event]:
        self._populate()
        assert self._events is not None
        result = self._events
        if session_id:
            result = [e for e in result if e.session_id == session_id]
        if exclude_session_id:
            result = [e for e in result if e.session_id != exclude_session_id]
        if kind:
            result = [e for e in result if e.kind == kind]
        if since:
            result = [e for e in result if e.timestamp >= since]
        if not ascending:
            result = list(reversed(result))
        if limit > 0:
            result = result[:limit]
        return result

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        session_ids: Iterable[str] | None = None,
        exclude_session_id: str | None = None,
        active_only: bool = True,
        include_expired: bool = False,
    ) -> list[EventHit]:
        """Simple term-match search.

        BrainEventStore has no FTS index; this is a fallback for direct
        callers. The real retrieval surface is HybridRecallBackend +
        Vista; this method exists so EventStore-shaped callers do not
        crash. Scores are 1/(rank+1) so callers can still rank hits.
        """
        self._populate()
        assert self._events is not None
        terms = [t.lower() for t in re.findall(r"[\w'-]{2,}", query, flags=re.UNICODE)]
        if not terms:
            return []
        sessions = set(session_ids or ())
        hits: list[tuple[Event, int]] = []
        for event in self._events:
            if sessions and event.session_id not in sessions:
                continue
            if exclude_session_id and event.session_id == exclude_session_id:
                continue
            content_lower = event.content.lower()
            matches = sum(1 for term in terms if term in content_lower)
            if matches:
                hits.append((event, matches))
        hits.sort(key=lambda pair: (pair[1], pair[0].timestamp), reverse=True)
        hits = hits[:max(0, limit)]
        return [
            EventHit(event=event, score=1.0 / (index + 1), source="brain-fts-fallback")
            for index, (event, _match_count) in enumerate(hits)
        ]

    def count(self) -> int:
        self._populate()
        assert self._events is not None
        return len(self._events)

    def verify(self) -> tuple[bool, int, str | None]:
        """Trivially True; Brain is authoritative on its own.

        The local SQLite EventStore's hash-chain verification does not
        apply to a read-only view; downstream callers that rely on a
        verified count still get the right shape.
        """
        self._populate()
        assert self._events is not None
        return (True, len(self._events), None)

    # ---- Write surface (all blocked) ------------------------------------

    def append(self, *args: Any, **kwargs: Any) -> None:
        raise ReadOnlyBrainError(
            "BrainEventStore is read-only; writes land in the Brain itself."
        )

    def append_idempotent(self, *args: Any, **kwargs: Any) -> None:
        raise ReadOnlyBrainError(
            "BrainEventStore is read-only; writes land in the Brain itself."
        )

    def correct(self, *args: Any, **kwargs: Any) -> None:
        raise ReadOnlyBrainError(
            "BrainEventStore is read-only; corrections land in the Brain itself."
        )

    # ---- Forced reset -----------------------------------------------------

    def rebuild(self) -> None:
        """Drop the in-memory cache; next read re-queries the Brain."""
        self._events = None
        self._by_id = None


__all__ = [
    "BrainEventStore",
    "BrainEventStoreConfig",
    "DEFAULT_BRAIN_QUERIES",
    "GraphClientLike",
    "ReadOnlyBrainError",
]
