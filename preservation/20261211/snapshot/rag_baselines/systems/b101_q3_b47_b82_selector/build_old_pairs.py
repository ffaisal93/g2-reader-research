#!/usr/bin/env python3
import json
from pathlib import Path

R = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")

def load(path, id_key):
    out = {}
    for f in path.glob("*.json"):
        x = json.load(open(f)); out[x[id_key]] = x
    return out

def write_pairs(destination, left, traces, family):
    destination.mkdir(parents=True, exist_ok=True)
    ids = set(left) & set(traces)
    if len(ids) != 1514: raise RuntimeError({family: len(ids)})
    for q in ids:
        trace = traces[q]
        if family == "q35":
            pair = {**trace, "direct_answer_draft": left[q]["answer"]}
        else:
            pair = {**trace, "b47_answer": left[q]["answer"], "b82_answer": trace["answer"]}
        (destination / f"{q}.json").write_text(json.dumps(pair, ensure_ascii=False) + "\n")
    return len(ids)

packet = R / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/complete1514"
q35_base = load(packet / "qwen35_2b_base_visual/records", "question_id")
q35_b82 = load(R / "experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records", "id")
q3_b47 = load(packet / "b47/records", "question_id")
q3_b82 = load(R / "experiments/b82_modular_agent/evaluation/complete1514_selected/records", "id")
n35 = write_pairs(R / "experiments/b100_q35_base_b82_selector/evaluation/old1514_pairs", q35_base, q35_b82, "q35")
n3 = write_pairs(R / "experiments/b101_q3_b47_b82_selector/evaluation/old1514_pairs", q3_b47, q3_b82, "q3")
print(json.dumps({"status": "PASS", "q35": n35, "q3": n3}))
