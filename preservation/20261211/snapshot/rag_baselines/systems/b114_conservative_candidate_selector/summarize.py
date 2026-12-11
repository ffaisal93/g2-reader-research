#!/usr/bin/env python3
"""Score B114 exactly by reusing frozen judgments of the selected candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


KEYS = ("correct", "factually_correct", "complete")


def judgments(path: Path) -> dict[str, dict]:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row["question_id"]] = row["judge"]
    return values


def records(path: Path) -> dict[str, dict]:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row["id"]] = row
    return values


def metrics(ids: list[str], values: dict[str, dict]) -> dict:
    return {"n": len(ids), **{key: {"count": sum(values[q][key] for q in ids),
        "percent": 100 * sum(values[q][key] for q in ids) / len(ids)} for key in KEYS}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--a-judgments", type=Path, required=True)
    parser.add_argument("--b-judgments", type=Path, required=True)
    parser.add_argument("--visdom-judgments", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", default="B114 strict selector: B108 prompt candidate A + trained-B112 candidate B")
    parser.add_argument("--a-name", default="b108")
    parser.add_argument("--b-name", default="trained_b112")
    args = parser.parse_args()
    rows, a, b, vis = records(args.records), judgments(args.a_judgments), judgments(args.b_judgments), judgments(args.visdom_judgments)
    if not (len(rows) == len(a) == len(b) == len(vis) == 2271): raise RuntimeError((len(rows), len(a), len(b), len(vis)))
    chosen = {q: (b[q] if row["selected_candidate"] == "B" else a[q]) for q, row in rows.items()}
    panel = {row["id"] for row in json.loads(args.panel_manifest.read_text())}
    full, heldout = sorted(rows), sorted(set(rows) - panel)
    result = {"system": args.system,
              "selection": {"A": sum(x["selected_candidate"] == "A" for x in rows.values()),
                            "B": sum(x["selected_candidate"] == "B" for x in rows.values())},
              "full2271": {"selected_system": metrics(full, chosen), args.a_name: metrics(full, a), args.b_name: metrics(full, b), "visdom_b47": metrics(full, vis)},
              "heldout2121": {"selected_system": metrics(heldout, chosen), args.a_name: metrics(heldout, a), args.b_name: metrics(heldout, b), "visdom_b47": metrics(heldout, vis)},
              "diagnostic_panel_ids_excluded_from_heldout": len(panel)}
    args.output.mkdir(parents=True, exist_ok=True)
    inherited = args.output / "judgments"
    inherited.mkdir(exist_ok=True)
    for qid, judge in chosen.items():
        (inherited / f"b114__{qid}.json").write_text(json.dumps({
            "arm": "b114_q35", "question_id": qid,
            "judge": judge, "inherited_from_selected_candidate": rows[qid]["selected_candidate"]
        }, ensure_ascii=False, indent=2) + "\n")
    (args.output / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"# {args.system}", "", f"Choices: A={result['selection']['A']}, B={result['selection']['B']}", ""]
    for split in ("full2271", "heldout2121"):
        lines += [f"## {split}", "", "| System | Strict | Factual | Complete |", "|---|---:|---:|---:|"]
        for name, value in result[split].items():
            cells = [f"{value[k]['percent']:.2f}% ({value[k]['count']})" for k in KEYS]
            lines.append(f"| {name} | {' | '.join(cells)} |")
        lines.append("")
    (args.output / "RESULTS.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
