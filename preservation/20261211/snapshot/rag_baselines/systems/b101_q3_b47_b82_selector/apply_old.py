#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

R = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")

def load(path, arm=None):
    out = {}
    for f in path.glob("*.json"):
        x = json.load(open(f))
        if arm is not None and x.get("arm") != arm: continue
        out[x.get("id") or x.get("question_id")] = x
    return out

ap = argparse.ArgumentParser(); ap.add_argument("--family", choices=("q3", "q35"), required=True); a = ap.parse_args()
if a.family == "q35":
    e = R / "experiments/b100_q35_base_b82_selector"
    left = load(R / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic_qwen35_2b_base_visual/records")
    right = load(R / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments")
    left_name = "base"
else:
    e = R / "experiments/b101_q3_b47_b82_selector"
    left = load(R / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records", "b47")
    right = load(R / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records")
    left_name = "b47"
predictions = load(e / "selector/old1514_predictions")
threshold = json.load(open(e / "RESULTS.json"))["threshold"]
ids = set(predictions) & set(left) & set(right)
if len(ids) != 1514: raise RuntimeError({"aligned": len(ids), "predictions": len(predictions)})
b82_routes = sum(predictions[q]["probability_b82"] >= threshold for q in ids)
metrics = {}
for key in ("correct", "factually_correct", "complete"):
    count = sum((right[q]["judge"][key] if predictions[q]["probability_b82"] >= threshold
                 else left[q]["judge"][key]) for q in ids)
    metrics[key] = {"count": count, "rate": count / len(ids)}
report = {"status": "PASS", "family": a.family, "evaluation": "original1514",
          "training_or_calibration_on_original_eval": False, "threshold_source": "balanced-training validation",
          "evaluation_records": len(ids), "b82_routes": b82_routes, f"{left_name}_routes": len(ids)-b82_routes,
          "metrics": metrics,
          f"{left_name}_strict": sum(left[q]["judge"]["correct"] for q in ids)/len(ids),
          "b82_strict": sum(right[q]["judge"]["correct"] for q in ids)/len(ids),
          "oracle_strict": sum(left[q]["judge"]["correct"] or right[q]["judge"]["correct"] for q in ids)/len(ids)}
report["sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
(e / "OLD1514_RESULTS.json").write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2))
