"""Tests for willow_substrate.backends.brain.BrainEventStore.

Unit tests use a FakeGraphClient that returns canned Cypher rows; no live
Brain is contacted. One opt-in live test runs against a real GraphClient
when ``WILLOW_BRAIN_LIVE_TEST=1`` is set in the environment.
"""
from __future__ import annotations

import os

import unittest

from willow_substrate.backends.brain import (
    BrainEventStore,
    BrainEventStoreConfig,
    DEFAULT_BRAIN_QUERIES,
    ReadOnlyBrainError,
)


class FakeGraphClient:
    """Return pre-canned rows for the three DEFAULT_BRAIN_QUERIES."""

    def __init__(
        self,
        diary: list[dict] | None = None,
        dawn: list[dict] | None = None,
        engram: list[dict] | None = None,
    ):
        self.diary = diary or []
        self.dawn = dawn or []
        self.engram = engram or []
        self.calls: list[str] = []

    def run(self, query: str, parameters: dict | None = None):
        self.calls.append(query)
        if "MATCH (d:DiaryEntry)" in query:
            return self.diary
        if "MATCH (d:DawnSummation)" in query:
            return self.dawn
        if "MATCH (e:Engram" in query:
            return self.engram  # composed_engram query
        return []


def _diary_row(eid: str, actor: str, head: str, body: str, ts: str) -> dict:
    return {"eid": eid, "actor": actor, "head": head, "body": body, "ts": ts}


def _dawn_row(eid: str, actor: str, head: str, body: str, ts: str) -> dict:
    return {"eid": eid, "actor": actor, "head": head, "body": body, "ts": ts}


def _engram_row(eid: str, name: str, body: str, ts: str) -> dict:
    """Shape from the composed-engram query: head=name, body contains
    motion_towards and (optionally) constituents."""
    return {"eid": eid, "actor": "Willow-Engram", "head": name, "body": body, "ts": ts}


class BrainEventStoreTests(unittest.TestCase):

    # ---- Construction + lazy load ---------------------------------------------

    def test_construction_does_not_query(self):
        client = FakeGraphClient()
        store = BrainEventStore(client)
        assert client.calls == []
        assert store._events is None

    def test_count_triggers_populate(self):
        client = FakeGraphClient(diary=[_diary_row("d1", "peter", "note", "body", "2026-11-20T10:00:00Z")])
        store = BrainEventStore(client)
        assert store.count() == 1
        assert len(client.calls) == 3  # diary, dawn, engram

    def test_rebuild_forces_requery(self):
        client = FakeGraphClient(diary=[_diary_row("d1", "peter", "note", "body", "2026-11-20T10:00:00Z")])
        store = BrainEventStore(client)
        store.count()
        store.rebuild()
        store.count()
        assert len(client.calls) == 6  # three queries x two populate passes

    # ---- Node -> Event mapping ------------------------------------------------

    def test_diary_row_maps_to_note_event(self):
        client = FakeGraphClient(
            diary=[_diary_row("d1", "peter", "closed the house-mend", "memory.db rebuilt", "2026-11-17T09:00:00Z")],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10)
        assert len(events) == 1
        event = events[0]
        assert event.id == "brain-note-d1"
        assert event.kind == "note"
        assert event.actor == "peter"
        assert "closed the house-mend" in event.content
        assert "memory.db rebuilt" in event.content
        assert event.session_id == "brain"
        assert event.metadata["source"] == "brain"
        assert event.metadata["brain_element_id"] == "d1"

    def test_dawn_row_maps_to_summation_event(self):
        client = FakeGraphClient(
            dawn=[_dawn_row("w1", "Willow-Dream", "what landed", "memory held", "2026-11-18T12:00:00Z")],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10)
        assert len(events) == 1
        assert events[0].id == "brain-summation-w1"
        assert events[0].kind == "summation"
        assert events[0].actor == "Willow-Dream"

    def test_rows_without_timestamp_are_skipped(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "has ts", "body", "2026-11-20T10:00:00Z"),
                _diary_row("d2", "peter", "no ts", "body", ""),
                _diary_row("d3", "peter", "null ts", "body", None),
            ],
        )
        store = BrainEventStore(client)
        assert store.count() == 1
        assert store.get("brain-note-d1") is not None
        assert store.get("brain-note-d2") is None
        assert store.get("brain-note-d3") is None

    def test_rows_without_content_are_skipped(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "", "", "2026-11-20T10:00:00Z"),
                _diary_row("d2", "peter", "has head", "", "2026-11-20T11:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        assert store.count() == 1
        assert store.get("brain-note-d2") is not None

    # ---- events() filters -----------------------------------------------------

    def test_events_returned_most_recent_first_by_default(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "earlier", "body1", "2026-11-10T10:00:00Z"),
                _diary_row("d2", "peter", "later", "body2", "2026-11-20T10:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10)
        assert events[0].id == "brain-note-d2"
        assert events[1].id == "brain-note-d1"

    def test_events_ascending_reverses(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "earlier", "body", "2026-11-10T10:00:00Z"),
                _diary_row("d2", "peter", "later", "body", "2026-11-20T10:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10, ascending=True)
        assert events[0].id == "brain-note-d1"

    def test_events_kind_filter(self):
        client = FakeGraphClient(
            diary=[_diary_row("d1", "peter", "h", "b", "2026-11-20T10:00:00Z")],
            dawn=[_dawn_row("w1", "w", "h", "b", "2026-11-20T11:00:00Z")],
        )
        store = BrainEventStore(client)
        assert len(store.events(limit=10, kind="note")) == 1
        assert len(store.events(limit=10, kind="summation")) == 1
        assert len(store.events(limit=10)) == 2

    def test_events_since_filter(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "old", "b", "2026-01-01T00:00:00Z"),
                _diary_row("d2", "peter", "new", "b", "2026-11-20T10:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10, since="2026-06-01T00:00:00+00:00")
        assert len(events) == 1
        assert events[0].id == "brain-note-d2"

    def test_events_limit_respected(self):
        client = FakeGraphClient(
            diary=[
                _diary_row(f"d{i}", "peter", f"h{i}", "b", f"2026-11-{i:02d}T10:00:00Z")
                for i in range(1, 6)
            ],
        )
        store = BrainEventStore(client)
        assert len(store.events(limit=3)) == 3

    # ---- search ---------------------------------------------------------------

    def test_search_matches_content(self):
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "stroke six", "Opus 5 revert", "2026-07-31T10:00:00Z"),
                _diary_row("d2", "peter", "house-mend", "memory rebuilt", "2026-11-17T09:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        hits = store.search("stroke")
        assert len(hits) == 1
        assert hits[0].event.id == "brain-note-d1"

    def test_search_empty_query_returns_empty(self):
        client = FakeGraphClient(diary=[_diary_row("d1", "peter", "h", "b", "2026-11-20T10:00:00Z")])
        store = BrainEventStore(client)
        assert store.search("") == []

    def test_composed_engram_row_maps_to_composed_engram_event(self):
        """Composed engrams land as Event(kind="composed_engram") with the composed body.

        The kind is composed_engram (not engram) so EVENT_KIND_BIAS=1.0
        applies only to Peter-vetted compositions; auto-extracted peer-turn
        engrams keep the measurement-derived 0.6.
        """
        client = FakeGraphClient(
            engram=[_engram_row(
                "ge1",
                "legitimacy-glass-palace",
                "vindication through pointing, not proving\n\nConstituents: [peter-verbatim-glass-elevator]",
                "2026-05-19T15:00:00Z",
            )],
        )
        store = BrainEventStore(client)
        events = store.events(limit=10)
        assert len(events) == 1
        event = events[0]
        assert event.id == "brain-composed_engram-ge1"
        assert event.kind == "composed_engram"
        assert event.actor == "Willow-Engram"
        assert "legitimacy-glass-palace" in event.content
        assert "vindication through pointing" in event.content
        assert "Constituents:" in event.content

    def test_composed_engram_cypher_filters_by_agent_and_latest_version(self):
        """The baked composed_engram query must filter strictly on
        Willow-Engram agent and exclude superseded versions (Brain has
        ~6K transient-attention :Engram nodes that must stay out)."""
        query = DEFAULT_BRAIN_QUERIES["composed_engram"]
        assert "agent: 'Willow-Engram'" in query
        assert "SUPERSEDES" in query

    def test_search_breaks_ties_newest_first(self):
        """Equal match counts tie-break on timestamp, newest first.

        Fix for Willow's 2026-11-20 review nit 1 (was oldest-first).
        """
        client = FakeGraphClient(
            diary=[
                _diary_row("d1", "peter", "shared term here", "body", "2026-01-01T00:00:00Z"),
                _diary_row("d2", "peter", "shared term here", "body", "2026-11-20T00:00:00Z"),
                _diary_row("d3", "peter", "shared term here", "body", "2026-06-15T00:00:00Z"),
            ],
        )
        store = BrainEventStore(client)
        hits = store.search("shared")
        assert [h.event.id for h in hits] == [
            "brain-note-d2",
            "brain-note-d3",
            "brain-note-d1",
        ]

    # ---- Write path refuses ---------------------------------------------------

    def test_append_raises(self):
        store = BrainEventStore(FakeGraphClient())
        with self.assertRaises(ReadOnlyBrainError):
            store.append("content", actor="x", kind="note", session_id="s")

    def test_append_idempotent_raises(self):
        store = BrainEventStore(FakeGraphClient())
        with self.assertRaises(ReadOnlyBrainError):
            store.append_idempotent("content", actor="x", kind="note", session_id="s")

    def test_correct_raises(self):
        store = BrainEventStore(FakeGraphClient())
        with self.assertRaises(ReadOnlyBrainError):
            store.correct("id", "content", actor="x")

    # ---- verify ---------------------------------------------------------------

    def test_verify_is_trivially_true(self):
        client = FakeGraphClient(
            diary=[_diary_row("d1", "peter", "h", "b", "2026-11-20T10:00:00Z")],
        )
        store = BrainEventStore(client)
        ok, count, err = store.verify()
        assert ok is True
        assert count == 1
        assert err is None

    # ---- Config overrides ------------------------------------------------------

    def test_custom_queries_override_defaults(self):
        custom = {"custom": "MATCH (d:Fake) RETURN d"}
        client = FakeGraphClient()
        store = BrainEventStore(client, config=BrainEventStoreConfig(queries=custom))
        store.count()
        assert client.calls == ["MATCH (d:Fake) RETURN d"]

    def test_default_queries_use_firewall_safe_cypher(self):
        """The baked queries MUST be read-only.

        Catches the destructive-keyword classes the review checklist bans.
        Uses word-boundary matching so property names like ``CREATED`` do
        not trigger the ``CREATE`` keyword check.
        """
        import re

        forbidden = ("CREATE", "MERGE", "SET", "DELETE", "DETACH", "DROP", "REMOVE")
        for name, query in DEFAULT_BRAIN_QUERIES.items():
            for keyword in forbidden:
                pattern = re.compile(rf"\b{keyword}\b", re.IGNORECASE)
                matches = pattern.findall(query)
                assert not matches, (
                    f"query {name!r} contains forbidden keyword {keyword!r}: {matches}"
                )

    # ---- Opt-in live test ------------------------------------------------------

    @unittest.skipIf(
        os.environ.get("WILLOW_BRAIN_LIVE_TEST") != "1",
        reason="opt-in live test; set WILLOW_BRAIN_LIVE_TEST=1 to enable",
    )
    def test_live_brain_read(self):
        """Smoke against the real Brain. Requires GraphClient + firewall up."""
        try:
            from core.clients.graph_client import GraphClient
        except ImportError:
            self.skipTest("GraphClient from MSG not importable in this process")
        client = GraphClient(agent_id="willow-substrate-reader-test")
        try:
            store = BrainEventStore(client)
            count = store.count()
            assert count >= 0
            if count > 0:
                events = store.events(limit=3)
                assert len(events) <= 3
                for event in events:
                    assert event.content
                    assert event.timestamp
        finally:
            client.close()
