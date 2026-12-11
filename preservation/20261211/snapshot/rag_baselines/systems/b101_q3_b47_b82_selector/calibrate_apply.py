#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

def load_dir(path, key="id"):
    out = {}
    for f in path.glob("*.json"):
        x = json.load(open(f)); out[x.get(key) or x["question_id"]] = x
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--b99", type=Path, required=True); a = ap.parse_args(); e = a.experiment
    validation = {x["id"]: x for x in map(json.loads, open(e / "selector/data/validation.jsonl"))}
    predictions = load_dir(e / "selector/validation_predictions")
    if set(validation) != set(predictions): raise RuntimeError((len(validation), len(predictions)))
    candidates = sorted({0.0, 1.0, *[x["probability_planned"] for x in predictions.values()]})
    best = None
    for threshold in candidates:
        correct = sum((row["b82_correct"] if predictions[q]["probability_planned"] >= threshold
                       else row["b47_correct"]) for q, row in validation.items())
        switches_to_b47 = sum(predictions[q]["probability_planned"] < threshold for q in validation)
        score = (correct, -switches_to_b47)
        if best is None or score > best[0]: best = (score, threshold)
    threshold = best[1]
    ep = load_dir(e / "selector/eval_predictions")
    j47 = load_dir(a.b99 / "evaluation/judgments/q3_b47", "question_id")
    j82 = load_dir(a.b99 / "evaluation/judgments/q3_trained_b82", "question_id")
    ids = set(ep) & set(j47) & set(j82)
    metrics = {}
    b82_routes = sum(ep[q]["probability_b82"] >= threshold for q in ids)
    for key in ("correct", "factually_correct", "complete"):
        count = sum((j82[q]["judge"][key] if ep[q]["probability_b82"] >= threshold
                     else j47[q]["judge"][key]) for q in ids)
        metrics[key] = {"count": count, "rate": count / len(ids)}
    report = {"status": "PASS", "evaluation_outcomes_used_for_training_or_threshold": False,
              "validation_records": len(validation), "validation_correct": best[0][0],
              "validation_b47_routes": -best[0][1], "threshold": threshold,
              "evaluation_records": len(ids), "b82_routes": b82_routes,
              "b47_routes": len(ids) - b82_routes, "metrics": metrics,
              "b47_strict": sum(j47[q]["judge"]["correct"] for q in ids) / len(ids),
              "b82_strict": sum(j82[q]["judge"]["correct"] for q in ids) / len(ids),
              "oracle_strict": sum(j47[q]["judge"]["correct"] or j82[q]["judge"]["correct"] for q in ids) / len(ids)}
    report["sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    (e / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
