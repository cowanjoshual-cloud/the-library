#!/usr/bin/env python3
"""Offline retrieval eval for The Library's memory.

Samples real folios, queries each one's title, and reports whether the folio
(and its linked folios) comes back in the top-k, plus how much of the result
is near-duplicate noise. No LLM calls and no graph mutations.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from difflib import SequenceMatcher

DEFAULT_STORAGE = "/home/josh/library_project/library"
ENTRY_RE = re.compile(r"(entry_\d+_[^)\s]*?\.md)")


def parse_folio(path: str) -> dict:
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    entry_id = os.path.basename(path)[: -len(".md")]
    title = entry_id
    m = re.search(r"^#\s*(?:Library Folio:\s*)?(.*?)\s*$", text, re.M)
    if m:
        title = m.group(1).strip() or entry_id
    linked = {m.group(1)[:-3] for m in ENTRY_RE.finditer(text)}
    linked.discard(entry_id)
    return {"entry_id": entry_id, "title": title, "linked": sorted(linked), "path": path}


def norm_title(title: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", title.lower()).split()
    return " ".join(words[:8])


def similar(a: str, b: str) -> bool:
    return SequenceMatcher(None, norm_title(a), norm_title(b)).ratio() >= 0.8


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--storage", default=DEFAULT_STORAGE)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from memory import TheLibraryMemory

    entries = []
    for sub in ("entries", "knowledge"):
        d = os.path.join(args.storage, sub)
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if name.endswith(".md"):
                    entries.append(parse_folio(os.path.join(d, name)))
    entries.sort(key=lambda x: x["entry_id"])
    if not entries:
        print("no folios found", file=sys.stderr)
        return 2

    step = max(1, len(entries) // args.limit)
    sample = entries[::step][: args.limit]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mem = TheLibraryMemory(storage_dir=args.storage)

    results = []
    for case in sample:
        try:
            hits = mem.recall(
                case["title"], depth=args.depth, top_k=args.top_k, reinforce=False
            )
        except TypeError:
            # Older memory.py has no read-only mode.
            hits = mem.recall(case["title"], depth=args.depth, top_k=args.top_k)
        hits = hits[: args.top_k]
        ids = [h.get("entry_id") for h in hits]
        titles = [h.get("title", "") for h in hits]
        rank = ids.index(case["entry_id"]) + 1 if case["entry_id"] in ids else None
        represented = any(
            h.get("entry_id") == case["entry_id"]
            or similar(h.get("title", ""), case["title"])
            for h in hits
        )
        linked_hits = len(set(ids) & set(case["linked"]))
        duplicates = 0
        for i in range(len(titles)):
            for j in range(i + 1, len(titles)):
                if similar(titles[i], titles[j]):
                    duplicates += 1
        results.append(
            {
                "query": case["title"][:200],
                "source": case["entry_id"],
                "source_rank": rank,
                "represented": represented,
                "linked": len(case["linked"]),
                "linked_hits": linked_hits,
                "duplicate_pairs": duplicates,
                "unique": len({norm_title(t) for t in titles}),
                "returned": ids,
            }
        )

    n = len(results)
    summary = {
        "cases": n,
        "source_at_1": sum(1 for r in results if r["source_rank"] == 1),
        "source_at_k": sum(1 for r in results if r["source_rank"] is not None),
        "relevant_at_k": sum(1 for r in results if r["represented"]),
        "linked_hits_avg": round(sum(r["linked_hits"] for r in results) / n, 2),
        "duplicate_pairs_avg": round(sum(r["duplicate_pairs"] for r in results) / n, 2),
        "unique_avg": round(sum(r["unique"] for r in results) / n, 2),
        "top_k": args.top_k,
        "depth": args.depth,
    }
    payload = {"summary": summary, "results": results}
    print(json.dumps(payload, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())