#!/usr/bin/env python3
import glob
import json
from pathlib import Path

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
OUT = ROOT / "experiments/b99_balanced1500_eval/STRATIFIED_B82_TYPES.md"
MAIN = ROOT / "training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md"
B99_RESULTS = ROOT / "experiments/b99_balanced1500_eval/RESULTS.md"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_judgments(directory, arm=None):
    result = {}
    for path in glob.glob(str(Path(directory) / "*.json")):
        x = json.load(open(path))
        if arm is not None and x.get("arm") != arm:
            continue
        qid = x.get("question_id") or x.get("id")
        j = x["judge"]
        result[qid] = {
            "strict": bool(j.get("correct")),
            "factual": bool(j.get("factually_correct")),
            "complete": bool(j.get("complete")),
        }
    return result


AXES = ("planning_structure", "answer_cardinality", "terminal_operation")


def top_benefit_categories(taxonomy, base, b82, limit=2):
    """Return the strongest taxonomy labels by B82-minus-base strict gain."""
    rows = []
    for axis in AXES:
        for value in sorted({x[axis] for x in taxonomy.values()}):
            ids = {q for q, x in taxonomy.items() if x[axis] == value}
            base_rate = sum(base[q]["strict"] for q in ids) / len(ids)
            b82_rate = sum(b82[q]["strict"] for q in ids) / len(ids)
            rows.append({
                "axis": axis,
                "value": value,
                "n": len(ids),
                "delta": 100.0 * (b82_rate - base_rate),
            })
    positive = [x for x in sorted(rows, key=lambda z: (-z["delta"], z["axis"], z["value"])) if x["delta"] > 0]
    return positive[:limit]


def category_union(taxonomy, categories):
    selected = {(x["axis"], x["value"]) for x in categories}
    return {
        q for q, x in taxonomy.items()
        if any((axis, x[axis]) in selected for axis in AXES)
    }


def metrics(ids, judgments):
    missing = ids - judgments.keys()
    if missing:
        raise RuntimeError(f"missing {len(missing)} judgments; examples={sorted(missing)[:3]}")
    n = len(ids)
    vals = {}
    for key in ("strict", "factual", "complete"):
        count = sum(judgments[q][key] for q in ids)
        vals[key] = (count, 100.0 * count / n)
    return vals


def table(title, ids, systems):
    rows = []
    for name, judgments in systems.items():
        m = metrics(ids, judgments)
        rows.append((m["strict"][1], name, m))
    rows.sort(key=lambda z: (z[0], z[1]))
    lines = [
        f"### {title}",
        "",
        f"Subset size: **{len(ids):,} questions**.",
        "",
        "| Rank | System | Strict | Factual | Complete |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for rank, (_, name, m) in enumerate(rows, 1):
        def fmt(k):
            c, p = m[k]
            return f"{p:.2f}% ({c:,})"
        lines.append(
            f"| {rank} | {name} | {fmt('strict')} | {fmt('factual')} | {fmt('complete')} |"
        )
    return "\n".join(lines)


def replace_section(path, content):
    begin = "<!-- B82_STRATIFIED_BEGIN -->"
    end = "<!-- B82_STRATIFIED_END -->"
    text = path.read_text() if path.exists() else ""
    block = f"{begin}\n{content.rstrip()}\n{end}"
    if begin in text and end in text:
        pre, rest = text.split(begin, 1)
        _, post = rest.split(end, 1)
        text = pre.rstrip() + "\n\n" + block + post
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text)


def main():
    old_tax = {
        x["question_id"]: x
        for x in read_jsonl(ROOT / "experiments/b87_routing_taxonomy/results/taxonomy_final.jsonl")
    }
    new_tax = {
        x["question_id"]: x
        for x in read_jsonl(ROOT / "experiments/b99_balanced1500_eval/data/eval.jsonl")
    }

    old = ROOT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation"
    b85 = ROOT / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation"
    old_systems = {
        "Qwen3-2B": {
            "Base model": load_judgments(old / "semantic_qwen3vl2b_base_visual/records"),
            "Trained B82": load_judgments(ROOT / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records"),
            "Prompt-only B82": load_judgments(b85 / "prompt_qwen3_b82/judgments"),
            "B47": load_judgments(old / "semantic/records", "b47"),
        },
        "Qwen3.5-2B": {
            "Base model": load_judgments(old / "semantic_qwen35_2b_base_visual/records"),
            "Trained B82": load_judgments(b85 / "trained_qwen35_b82/judgments"),
            "Prompt-only B82": load_judgments(b85 / "prompt_qwen35_b82/judgments"),
            "B47 (optimized)": load_judgments(ROOT / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records"),
        },
    }

    newj = ROOT / "experiments/b99_balanced1500_eval/evaluation/judgments"
    new_systems = {
        "Qwen3-2B": {
            "Base model": load_judgments(newj / "q3_base"),
            "Trained B82": load_judgments(newj / "q3_trained_b82"),
            "Prompt-only B82": load_judgments(newj / "q3_prompt_b82"),
            "B47": load_judgments(newj / "q3_b47"),
        },
        "Qwen3.5-2B": {
            "Base model": load_judgments(newj / "q35_base"),
            "Trained B82": load_judgments(newj / "q35_trained_b82"),
            "Prompt-only B82": load_judgments(newj / "q35_prompt_b82"),
            "B47 (optimized)": load_judgments(newj / "q35_b47"),
        },
    }

    sections = [
        "## Results for the categories where planning helps most",
        "",
        "For each model family and evaluation set, taxonomy labels are ranked by the strict-correctness "
        "gain of **trained B82 over the matching base model**. The **planning-benefit** subset is the "
        "union of the top two positive labels; **all other** is its exact complement. This is a "
        "descriptive slice of the evaluated outcomes, not a deployable routing rule. Each result table "
        "is independently sorted in ascending order of strict correctness. All metrics reuse the "
        "frozen per-question Qwen3.5-27B judgments.",
    ]
    for label, taxonomy, systems in (
        ("New balanced 1,500-question evaluation", new_tax, new_systems),
        ("Old 1,514-question evaluation", old_tax, old_systems),
    ):
        sections += ["", f"## {label}", ""]
        for family in ("Qwen3-2B", "Qwen3.5-2B"):
            cats = top_benefit_categories(
                taxonomy, systems[family]["Base model"], systems[family]["Trained B82"]
            )
            good = category_union(taxonomy, cats)
            other = set(taxonomy) - good
            cat_text = "; ".join(
                f"`{x['axis']}={x['value']}` (n={x['n']:,}, B82−base {x['delta']:+.2f} points)"
                for x in cats
            )
            sections += [
                f"### {family}",
                "",
                f"Top planning-benefit labels: {cat_text}.",
                "",
                table(f"{family} — top planning-benefit categories", good, systems[family]),
                "",
                table(f"{family} — all other questions", other, systems[family]),
                "",
            ]

    content = "\n".join(sections).rstrip() + "\n"
    OUT.write_text(content)
    replace_section(MAIN, content)
    replace_section(B99_RESULTS, content)
    print(json.dumps({
        "output": str(OUT),
        "definition": "top-two positive taxonomy labels by trained-B82 minus base strict gain",
    }, indent=2))


if __name__ == "__main__":
    main()
