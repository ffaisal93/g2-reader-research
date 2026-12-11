#!/usr/bin/env python3
"""Build a dataset-balanced base-versus-prompt-B82 diagnostic panel."""

import argparse, json
from collections import defaultdict
from pathlib import Path

def load(paths, key):
    out={}
    for path in paths:
        for source in path.glob("*.json"):
            row=json.loads(source.read_text()); out[row[key]]=row
    return out

def take(ids, records, n):
    groups=defaultdict(list)
    for qid in sorted(ids): groups[records[qid]["dataset"]].append(qid)
    result=[]
    while len(result)<n and any(groups.values()):
        for dataset in sorted(groups):
            if groups[dataset] and len(result)<n: result.append(groups[dataset].pop(0))
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--traces",type=Path,nargs="+",required=True)
    p.add_argument("--base-judgments",type=Path,nargs="+",required=True); p.add_argument("--prompt-judgments",type=Path,nargs="+",required=True)
    p.add_argument("--diagnostics",type=Path,nargs="+",required=True); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    records=load(a.traces,"id"); base=load(a.base_judgments,"question_id"); prompt=load(a.prompt_judgments,"question_id")
    ids=set(records)&set(base)&set(prompt)
    groups={"protect_base":[q for q in ids if base[q]["judge"]["correct"] and not prompt[q]["judge"]["correct"]],
            "adopt_planning":[q for q in ids if prompt[q]["judge"]["correct"] and not base[q]["judge"]["correct"]],
            "both_correct":[q for q in ids if prompt[q]["judge"]["correct"] and base[q]["judge"]["correct"]],
            "neither_correct":[q for q in ids if not prompt[q]["judge"]["correct"] and not base[q]["judge"]["correct"]]}
    sizes={"protect_base":50,"adopt_planning":50,"both_correct":25,"neither_correct":25}; manifest=[]
    for group,values in groups.items():
        for qid in take(values,records,sizes[group]): manifest.append({"id":qid,"dataset":records[qid]["dataset"],"group":group})
    a.output.mkdir(parents=True,exist_ok=True); (a.output/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    wanted={x["id"] for x in manifest}; diagnostic={}
    for path in a.diagnostics:
        with path.open() as source:
            for line in source:
                row=json.loads(line); qid=row.get("question_id",row.get("id"))
                if qid in wanted:
                    row["question_id"] = qid
                    diagnostic[qid]=row
    with (a.output/"diagnostic.jsonl").open("w") as target:
        for qid in sorted(wanted): target.write(json.dumps(diagnostic[qid],ensure_ascii=False)+"\n")
    print(json.dumps({g:sum(x["group"]==g for x in manifest) for g in sizes},indent=2))
if __name__=="__main__": main()
