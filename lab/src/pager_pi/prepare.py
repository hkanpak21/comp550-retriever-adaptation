"""Prepare a BEIR dataset for the Pi runs.

    python3 -m pager_pi.prepare scifact

Reads lab/data/<name>/raw/<name>/ (the BEIR zip) and writes:
  lab/data/<name>/agent/corpus.jsonl   what the agent sees: opaque ids, title, text,
                                        shuffled, with no trace of the dataset name
  lab/data/<name>/heldout/queries.jsonl  the BEIR test queries
  lab/data/<name>/heldout/qrels.tsv      their relevance labels, on opaque ids
  lab/data/<name>/idmap.tsv              opaque id to BEIR id

The agent gets the corpus only. The BEIR train and dev queries are not used anywhere.
Opaque ids mean a leaked copy of the public labels cannot be joined to the corpus
without matching texts, which the audit would see.
"""

import csv
import json
import random
import sys
from pathlib import Path


def main(name: str) -> None:
    root = Path(__file__).resolve().parents[2] / "data" / name
    raw = root / "raw" / name
    docs = [json.loads(l) for l in open(raw / "corpus.jsonl")]
    rng = random.Random(550)
    rng.shuffle(docs)
    idmap = {d["_id"]: f"doc{i:05d}" for i, d in enumerate(docs)}

    (root / "agent").mkdir(parents=True, exist_ok=True)
    with open(root / "agent" / "corpus.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps({"id": idmap[d["_id"]], "title": d.get("title", ""), "text": d["text"]}, ensure_ascii=False) + "\n")
    with open(root / "idmap.tsv", "w") as f:
        for k, v in idmap.items():
            f.write(f"{v}\t{k}\n")

    queries = {q["_id"]: q["text"] for q in (json.loads(l) for l in open(raw / "queries.jsonl"))}
    qrels = {}
    with open(raw / "qrels" / "test.tsv") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for qid, did, score in r:
            if int(score) > 0:
                qrels.setdefault(qid, []).append(idmap[did])
    (root / "heldout").mkdir(exist_ok=True)
    with open(root / "heldout" / "queries.jsonl", "w") as f:
        for qid in sorted(qrels, key=int):
            f.write(json.dumps({"id": f"q{qid}", "text": queries[qid]}, ensure_ascii=False) + "\n")
    with open(root / "heldout" / "qrels.tsv", "w") as f:
        for qid in sorted(qrels, key=int):
            for did in qrels[qid]:
                f.write(f"q{qid}\t{did}\n")
    print(f"corpus {len(docs)} docs, heldout {len(qrels)} queries, {sum(map(len, qrels.values()))} relevant pairs")


if __name__ == "__main__":
    main(sys.argv[1])
