#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--traces',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 for p in a.traces.glob('*.json'):
  r=json.loads(p.read_text()); x={'id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':r['reference_answer'],'answer':r['direct_answer_draft']}; (a.output/f'{r["id"]}.json').write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
