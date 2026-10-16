from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
RESULTS = ROOT / "results"


def _normalise(text: str) -> str:
    text = re.sub(r"0x[0-9a-fA-F]+", "HEX", text)
    text = re.sub(r"/tmp/\S+", "PATH", text)
    return re.sub(r"\d+", "N", text)


def run() -> dict:
    labels = [json.loads(l) for l in (CORPUS / "labels.jsonl").read_text().splitlines() if l.strip()]
    sources = collections.Counter(r.get("source", "?") for r in labels)

    logs = collections.Counter()
    templates = collections.defaultdict(set)
    for p in sorted((CORPUS / "injected").glob("*.log")):
        cls = p.name.rsplit("-", 2)[0]
        logs[cls] += 1
        templates[cls].add(_normalise(p.read_text(errors="replace")))

    rows = [{"class": c, "log_files": logs[c], "distinct_templates": len(templates[c])}
            for c in sorted(logs)]
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "corpus_templates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    total_logs = sum(logs.values())
    total_tpl = sum(len(t) for t in templates.values())
    summary = (
        f"labelled samples by source: {dict(sources)}\n"
        f"injected/ folder: {total_logs} log files, {total_tpl} distinct templates "
        f"across {len(logs)} classes\n"
    )
    (RESULTS / "corpus_templates.txt").write_text(summary)
    print(summary, end="")
    return {"sources": dict(sources), "log_files": total_logs, "templates": total_tpl}


if __name__ == "__main__":
    run()
