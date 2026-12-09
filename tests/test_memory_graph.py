import datetime
import os
import tempfile

from memory import TheLibraryMemory


def make_memory() -> TheLibraryMemory:
    tmp = tempfile.mkdtemp(prefix="lib_graph_")
    return TheLibraryMemory(storage_dir=os.path.join(tmp, "library"))


def test_coactivation_updates_links_and_traversal():
    mem = make_memory()
    a = mem.add_entry("quantum foam topology braiding", "test")
    b = mem.add_entry("braid topology data structures memory", "test")
    c = mem.add_entry("bread dough hydration ratio", "test")
    na, nb, nc = mem.nodes[a], mem.nodes[b], mem.nodes[c]
    now = datetime.datetime.now()

    # Six co-activations push the pair above the traversal threshold.
    for _ in range(6):
        mem._hebbian_reinforcement([na, nb], now)

    pair = (min(a, b), max(a, b))
    assert mem.edge_weights[pair] >= mem.GRAPH_EDGE_MIN_WEIGHT
    assert b in na["links"] and a in nb["links"]

    # A single co-activation is below threshold and must not be traversed.
    mem._hebbian_reinforcement([na, nc], now)
    weak = (min(a, c), max(a, c))
    assert mem.edge_weights[weak] < mem.GRAPH_EDGE_MIN_WEIGHT

    hits = mem.recall("quantum foam topology braiding", top_k=2, depth=1, reinforce=False)
    ids = [h["id"] for h in hits]
    assert b in ids, ids
    assert c not in ids, ids


def test_adjacency_filters_weak_edges_and_traversal_caps_fanout():
    mem = make_memory()
    a = mem.add_entry("quantum foam topology", "test")
    seeds = [mem.add_entry(f"braid pattern memory {i}", "test") for i in range(10)]
    weak = mem.add_entry("bridal veil fabric care", "test")
    na = mem.nodes[a]
    now = datetime.datetime.now()
    for s in seeds:
        for _ in range(6):
            mem._hebbian_reinforcement([na, mem.nodes[s]], now)
    mem._hebbian_reinforcement([na, mem.nodes[weak]], now)

    adj = mem._weighted_adjacency()
    neighbours = [i for i, _w in adj.get(a, [])]
    assert len(neighbours) == 10
    assert weak not in neighbours
    assert all(mem.edge_weights[(min(a, i), max(a, i))] >= mem.GRAPH_EDGE_MIN_WEIGHT for i in neighbours)

    # Only `a` matches the query, so the result set shows the fan-out cap.
    hits = mem.recall("quantum foam topology", top_k=10, depth=2, reinforce=False)
    assert len(hits) <= 1 + mem.GRAPH_MAX_FANOUT, hits
    assert weak not in [h["id"] for h in hits]


def test_link_list_is_capped():
    mem = make_memory()
    a = mem.add_entry("capped link list target", "test")
    na = mem.nodes[a]
    for i in range(20):
        b = mem.add_entry(f"capped link list neighbour {i}", "test")
        mem._add_link(a, b)
    assert len(na["links"]) == mem.MAX_LINKS_PER_NODE


def test_deduplicate_keeps_one_and_can_be_disabled():
    mem = make_memory()
    a = mem.add_entry("quantum foam topology braiding", "test")
    b = mem.add_entry("quantum foam topology braiding copy", "test")
    hits = mem.recall("quantum foam topology braiding", top_k=5, depth=0, reinforce=False)
    ids = [h["id"] for h in hits]
    assert sum(i in ids for i in (a, b)) == 1
    raw = mem.recall(
        "quantum foam topology braiding", top_k=5, depth=0, reinforce=False, dedupe=False
    )
    assert sum(h["id"] in (a, b) for h in raw) == 2