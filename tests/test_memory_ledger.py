from datetime import datetime, timezone

import pytest

from memory_ledger import MemoryLedger


def test_memory_requires_provenance_and_valid_type(tmp_path):
    ledger = MemoryLedger(str(tmp_path / "memory_records.jsonl"))
    with pytest.raises(ValueError, match="source reference"):
        ledger.propose("Josh prefers concise answers")
    with pytest.raises(ValueError, match="Memory type"):
        ledger.propose("Some claim", kind="guess", source_refs=["folio:1"])


def test_candidate_confirmation_retraction_and_replay(tmp_path):
    path = tmp_path / "memory_records.jsonl"
    ledger = MemoryLedger(str(path))
    candidate = ledger.propose(
        "The Library keeps open host access by default",
        kind="preference",
        source_refs=["folio:entry-1"],
        confidence=0.95,
        tags=["library", "access"],
    )
    assert candidate["status"] == "candidate"
    assert ledger.search("open host access") == []
    assert ledger.search("open host access", include_candidates=True)[0]["id"] == candidate["id"]

    active = ledger.confirm(candidate["id"])
    assert active["status"] == "active"
    assert ledger.search("open host access")[0]["source_refs"] == ["folio:entry-1"]

    reloaded = MemoryLedger(str(path))
    assert reloaded.get(candidate["id"])["status"] == "active"
    retracted = reloaded.retract(candidate["id"], "User corrected the preference")
    assert retracted["status"] == "retracted"
    assert MemoryLedger(str(path)).search("open host access") == []
    assert MemoryLedger(str(path)).event_count == 3


def test_supersession_keeps_old_value_for_historical_queries(tmp_path):
    ledger = MemoryLedger(str(tmp_path / "memory_records.jsonl"))
    old = ledger.propose("The pond bridge is 30 feet long", source_refs=["folio:old"])
    ledger.confirm(old["id"])
    change_time = datetime.now(timezone.utc).isoformat()
    new = ledger.supersede(old["id"], "The pond bridge is 40 feet long",
                           source_refs=["folio:new"], valid_from=change_time)

    assert new["status"] == "active"
    assert ledger.search("pond bridge 40 feet")[0]["id"] == new["id"]
    assert ledger.search("pond bridge 30 feet") == []
    past = "2000-01-01T00:00:00+00:00"
    assert ledger.search("pond bridge 30 feet", as_of=past)[0]["id"] == old["id"]
    assert ledger.get(old["id"])["status"] == "superseded"


def test_memory_panel_exposes_propose_confirm_and_recall(tmp_path):
    from gateway import ToolGateway
    from memory import TheLibraryMemory
    from panels import MemoryPanel

    memory = TheLibraryMemory(str(tmp_path / "library"))
    panel = MemoryPanel(memory, ToolGateway())
    proposed = panel.execute({"action": "memory_propose", "content": "The test project uses a single main branch",
                              "type": "decision"}, {"entry_id": "folio-123"})
    assert proposed["status"] == "success"
    record = proposed["data"]["record"]
    assert record["source_refs"] == ["folio:folio-123"]
    assert record["status"] == "candidate"

    confirmed = panel.execute({"action": "memory_confirm", "memory_id": record["id"]})
    assert confirmed["data"]["record"]["status"] == "active"
    recalled = panel.execute({"action": "recall", "query": "single main branch"})
    assert recalled["data"]["claims"][0]["id"] == record["id"]


def test_feedback_is_provenanced_and_smoothly_updates_utility(tmp_path):
    path = tmp_path / "memory_records.jsonl"
    ledger = MemoryLedger(str(path))
    candidate = ledger.propose("The tool returns JSON", source_refs=["folio:source"], confidence=0.8)
    ledger.confirm(candidate["id"])
    with pytest.raises(ValueError, match="task or folio"):
        ledger.record_feedback(candidate["id"], True, "")

    helpful = ledger.record_feedback(candidate["id"], True, "folio:task-1", "Used successfully")
    assert helpful["utility"] == {
        "helpful": 1, "unhelpful": 0, "count": 1, "score": 0.6667,
        "last_feedback_at": helpful["utility"]["last_feedback_at"],
    }
    mixed = ledger.record_feedback(candidate["id"], False, "folio:task-2", "Stale for this version")
    assert mixed["utility"]["count"] == 2
    assert mixed["utility"]["score"] == 0.5
    assert len(MemoryLedger(str(path)).get(candidate["id"])["feedback_events"]) == 2
