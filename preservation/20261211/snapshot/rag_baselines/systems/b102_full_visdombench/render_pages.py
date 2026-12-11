#!/usr/bin/env python3
"""Render one balanced PDF-manifest shard at the same 200 DPI as the frozen suite."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.open()]
    rows = [row for row in rows if row["render_shard"] == args.shard_index]
    rendered = skipped = 0
    for row in rows:
        output = args.asset_root / row["dataset"] / row["document"]
        output.mkdir(parents=True, exist_ok=True)
        expected = [output / f"page_{idx:04d}.png" for idx in range(row["pages"])]
        if all(path.is_file() and path.stat().st_size > 0 for path in expected):
            skipped += row["pages"]
            continue
        prefix = output / "render"
        subprocess.run(
            ["pdftoppm", "-r", "200", "-png", row["pdf_path"], str(prefix)],
            check=True,
        )
        generated = sorted(output.glob("render-*.png"))
        if len(generated) != row["pages"]:
            raise RuntimeError(
                f"Rendered {len(generated)} pages, expected {row['pages']}: {row['pdf_path']}"
            )
        for idx, source in enumerate(generated):
            source.replace(output / f"page_{idx:04d}.png")
        rendered += len(generated)
    print(json.dumps({"shard": args.shard_index, "pdfs": len(rows), "rendered": rendered, "skipped": skipped}))


if __name__ == "__main__":
    main()
