#!/usr/bin/env python3
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", type=Path, required=True)
ap.add_argument("--metadata", type=Path, required=True)
ap.add_argument("--b99", type=Path, required=True)
a = ap.parse_args()
e = a.experiment

def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]

def records(path):
    out = {}
    for f in path.glob("*.json"):
        x = json.load(open(f)); out[x["id"]] = x
    return out

meta = {x["id"]: x for x in jsonl(a.metadata)}
traces = records(e / "evaluation/q3_b82_train/records")
ids = set(meta) & set(traces)
if len(ids) != 1500:
    raise RuntimeError({"aligned": len(ids), "metadata": len(meta), "traces": len(traces)})

for arm in ("train_b47", "train_b82"):
    (e / f"evaluation/arms/{arm}/records").mkdir(parents=True, exist_ok=True)
(e / "training/pairs").mkdir(parents=True, exist_ok=True)
with open(e / "data/train_diagnostic.jsonl", "w") as h:
    for q in meta:
        m, t = meta[q], traces[q]
        h.write(json.dumps({"question_id": q, "dataset": m["dataset"], "question": m["question"],
                            "reference_answer": m["reference_answer"]}, ensure_ascii=False) + "\n")
        b47, b82 = t["direct_answer_draft"], t["answer"]
        common = {"id": q, "dataset": m["dataset"], "question": m["question"],
                  "reference_answer": m["reference_answer"]}
        for arm, answer in (("train_b47", b47), ("train_b82", b82)):
            out = {**common, "answer": answer, "selected_arm": arm}
            (e / f"evaluation/arms/{arm}/records/{q}.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")
        pair = {**t, "b47_answer": b47, "b82_answer": b82,
                "document_id": m.get("document_id"),
                "planning_structure": m["planning_structure"],
                "answer_cardinality": m["answer_cardinality"],
                "terminal_operation": m["terminal_operation"],
                "question_form": m["question_form"]}
        (e / f"training/pairs/{q}.json").write_text(json.dumps(pair, ensure_ascii=False) + "\n")

# Frozen evaluation pairs: B47 direct answer plus the complete trained-B82 trace.
eval_meta = {x["id"]: x for x in jsonl(a.b99 / "data/eval.jsonl")}
eval_traces = records(a.b99 / "evaluation/q3_trained_b82/records")
eval_b47 = records(a.b99 / "evaluation/arms/q3_b47/records")
(e / "evaluation/eval_pairs").mkdir(parents=True, exist_ok=True)
eval_ids = set(eval_meta) & set(eval_traces) & set(eval_b47)
if len(eval_ids) != 1500:
    raise RuntimeError({"eval_aligned": len(eval_ids)})
for q in eval_ids:
    t = eval_traces[q]
    pair = {**t, "direct_answer_draft": eval_b47[q]["answer"],
            "b47_answer": eval_b47[q]["answer"], "b82_answer": t["answer"]}
    (e / f"evaluation/eval_pairs/{q}.json").write_text(json.dumps(pair, ensure_ascii=False) + "\n")
print(json.dumps({"status": "PASS", "training_records": len(ids), "evaluation_records": len(eval_ids)}))
