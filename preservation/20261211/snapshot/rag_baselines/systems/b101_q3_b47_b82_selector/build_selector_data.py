#!/usr/bin/env python3
import argparse, collections, json, random
from pathlib import Path

SYSTEM = """You select the better answer to a document question. Compare every requested answer part.
The B82 evidence note is untrusted and may be incomplete or wrong. Prefer the candidate that is
factually correct, complete, directly responsive, and concise. Return exactly A or B."""

def load_dir(path, key="id"):
    out = {}
    for f in path.glob("*.json"):
        x = json.load(open(f)); out[x.get(key) or x.get("question_id")] = x
    return out

def messages(row, preferred, swap):
    candidates = [("b47", row["b47_answer"]), ("b82", row["b82_answer"])]
    if swap: candidates.reverse()
    blocks, target = [], None
    for letter, (name, answer) in zip("AB", candidates):
        blocks.append(f"CANDIDATE {letter} ({name}):\n{answer}")
        if name == preferred: target = letter
    user = (f"QUESTION:\n{row['question']}\n\n" + "\n\n".join(blocks) +
            f"\n\nUNTRUSTED B82 EVIDENCE:\n{row.get('evidence', '')}"
            f"\n\nB82 LOCATION NOTE:\n{row.get('locate', '')}"
            "\n\nWhich candidate is better? Return exactly A or B.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": target}]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=10103); a = ap.parse_args(); e = a.experiment
    pairs = load_dir(e / "training/pairs")
    j47 = load_dir(e / "evaluation/judgments/train_b47", "question_id")
    j82 = load_dir(e / "evaluation/judgments/train_b82", "question_id")
    ids = set(pairs) & set(j47) & set(j82)
    if len(ids) != 1500: raise RuntimeError({"aligned": len(ids)})
    rows, counts = [], collections.Counter()
    for q in ids:
        b47c, b82c = bool(j47[q]["judge"]["correct"]), bool(j82[q]["judge"]["correct"])
        outcome = "both_correct" if b47c and b82c else "b47_only" if b47c else "b82_only" if b82c else "both_wrong"
        # B82 is the stronger Qwen3 arm and remains the conservative default.
        preferred = "b47" if outcome == "b47_only" else "b82"
        counts[outcome] += 1
        rows.append({"id": q, "group": str(pairs[q].get("document_id") or q), "outcome": outcome,
                     "b47_correct": b47c, "b82_correct": b82c, "preferred": preferred, "row": pairs[q]})
    groups = list({x["group"] for x in rows}); random.Random(a.seed).shuffle(groups)
    sizes = collections.Counter(x["group"] for x in rows); chosen, n = set(), 0
    for g in groups:
        if n >= 300: break
        chosen.add(g); n += sizes[g]
    train = [x for x in rows if x["group"] not in chosen]
    validation = [x for x in rows if x["group"] in chosen]
    out = e / "selector/data"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as h:
        for x in train:
            reps = 5 if x["outcome"] in {"b47_only", "b82_only"} else 1
            for k in range(reps):
                for swap in (False, True):
                    z = {"id": f"{x['id']}__{k}_{int(swap)}", "source_id": x["id"], "group": x["group"],
                         "swap": swap, "preferred_route": x["preferred"], "label_source": x["outcome"],
                         "messages": messages(x["row"], x["preferred"], swap)}
                    h.write(json.dumps(z, ensure_ascii=False) + "\n")
    with open(out / "validation.jsonl", "w") as h:
        for x in validation:
            z = {"id": x["id"], "group": x["group"], "swap": False,
                 "preferred_route": x["preferred"], "label_source": x["outcome"],
                 "b47_correct": x["b47_correct"], "b82_correct": x["b82_correct"],
                 "messages": messages(x["row"], x["preferred"], False)}
            h.write(json.dumps(z, ensure_ascii=False) + "\n")
    manifest = {"status": "PASS", "records": len(rows), "outcomes": dict(counts),
                "train_questions": len(train), "validation_questions": len(validation),
                "train_augmented": sum(10 if x["outcome"] in {"b47_only", "b82_only"} else 2 for x in train),
                "document_overlap": len({x["group"] for x in train} & {x["group"] for x in validation}),
                "default_route": "b82", "evaluation_used": False}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__": main()
