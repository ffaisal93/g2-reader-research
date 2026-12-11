#!/usr/bin/env python3
import argparse, concurrent.futures, json, math, requests, time
from pathlib import Path
from build_selector_data import SYSTEM

def probability_b(choice):
    scores = {}
    entries = choice.get("logprobs", {}).get("content", [])
    if entries:
        for x in entries[0].get("top_logprobs", []):
            token = str(x.get("token", "")).strip().upper()
            if token in {"A", "B"}: scores[token] = float(x["logprob"])
    if len(scores) == 2:
        return 1 / (1 + math.exp(max(-50, min(50, scores["A"] - scores["B"]))))
    return 1.0 if choice.get("message", {}).get("content", "").strip().upper().startswith("B") else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True); ap.add_argument("--endpoint", required=True)
    ap.add_argument("--shard-index", type=int, required=True); ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    rows = [json.load(open(f)) for f in sorted(a.data.glob("*.json"))]
    rows = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard_index]
    a.output.mkdir(parents=True, exist_ok=True)
    def one(r):
        destination = a.output / f"{r['id']}.json"
        if destination.exists(): return
        user = (f"QUESTION:\n{r['question']}\n\nCANDIDATE A (b47):\n{r['b47_answer']}"
                f"\n\nCANDIDATE B (b82):\n{r['b82_answer']}"
                f"\n\nUNTRUSTED B82 EVIDENCE:\n{r.get('evidence', '')}"
                f"\n\nB82 LOCATION NOTE:\n{r.get('locate', '')}"
                "\n\nWhich candidate is better? Return exactly A or B.")
        request = {"model": "selector", "messages": [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": user}], "temperature": 0, "max_tokens": 1,
                   "logprobs": True, "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}}
        for k in range(5):
            try:
                response = requests.post(a.endpoint, json=request, timeout=300); response.raise_for_status(); break
            except Exception:
                if k == 4: raise
                time.sleep(2 ** k)
        choice = response.json()["choices"][0]
        result = {"id": r["id"], "probability_b82": probability_b(choice),
                  "generated": choice.get("message", {}).get("content", "")}
        temporary = destination.with_suffix(".tmp"); temporary.write_text(json.dumps(result) + "\n"); temporary.replace(destination)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool: list(pool.map(one, rows))
    print(json.dumps({"status": "PASS", "shard": a.shard_index, "records": len(rows)}))

if __name__ == "__main__": main()
