"""Publish the text-only baseline without mixing incomplete model evaluations."""
import fcntl,json,re
from pathlib import Path
from systems.b136_text_only_rag.run import ROOT,EXP
from systems.b126_b116_text_supplement.run import atomic,load,metrics
MODELS=json.loads((EXP/'MODELS.json').read_text())

def merge_tables(text):
 result=json.loads((EXP/'RESULTS.json').read_text());assert result['status']=='complete'
 for family,m in MODELS.items():
  label=m['label'].replace(' (B47 trained)','')
  heading=('### B47-based comparison: ' if m.get('trained') else ('### Base-only comparison: ' if family in ['q3','q35'] else '## Base-only comparison: '))+label
  start=text.index(heading);match=re.search(r'^#{1,3} ',text[start+len(heading):],re.M)
  end=start+len(heading)+match.start() if match else len(text)
  block=text[start:end];lines=block.splitlines();indices=[i for i,l in enumerate(lines) if l.startswith('| ') and len(l.strip('|').split('|'))==7 and '%' in l]
  assert indices,(family,heading)
  old=[lines[i] for i in indices if 'Best overall by average:' not in lines[i] and not lines[i].startswith('| Text-only RAG |')]
  s=result['models'][family]['scores'];row='| Text-only RAG | Text | 1 → 1 round | '+' | '.join('{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average'])
  old.append(row)
  old.sort(key=lambda l:float(l.strip('|').split('|')[-1].strip().strip('*').rstrip('%')))
  best=[c.strip() for c in old[-1].strip('|').split('|')];best[0]='Best overall by average: '+best[0]
  bestline='| '+' | '.join('**'+c+'**' for c in best)+' |'
  a=min(indices);b=max(indices);lines[a:b+1]=old+[bestline]
  text=text[:start]+'\n'.join(lines)+'\n'+text[end:]
 return text

def main():
 results={}
 for family,m in MODELS.items():
  parent=EXP/'evaluation'/family
  if len(list((parent/'judgments').glob('*.json')))!=2271:continue
  p=load(parent/'records');j=load(parent/'judgments','question_id');assert len(p)==len(j)==2271 and set(p)==set(j)
  results[family]={'label':m['label'],'scores':metrics(j.values()),'empty_answers':sum(not r['answer'].strip() for r in p.values()),'finish_length':sum(r['generation']['finish_reason']=='length' for r in p.values()),'sources':str(parent)}
 if not results:return
 done=len(results)==14;atomic(EXP/'RESULTS.json',{'status':'complete' if done else 'partial','questions_per_model':2271,'models':results,'answer_tokens':256})
 lines=['# Text-only RAG: full VisDoMBench','', 'One direct reader call with original-question BM25 top5 chunks. No images, planning, grounding or fusion. Same direct answer instruction as the visual baseline with modality terms changed; max256 answer tokens, temperature0, thinking off. Frozen Qwen3.5-27B judge.','', '| Model | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
 for f,r in results.items():
  s=r['scores'];lines.append('| '+r['label']+' | '+' | '.join('{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average']))
 (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 if done:
  atomic(EXP/'READY.json',{'status':'complete','models':14,'questions_per_model':2271})
  from systems.b133_base_model_summary import main as update
  with (ROOT/'experiments/RESULT_TABLE_UPDATE.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);update()
 print(json.dumps({'models_complete':len(results),'total':14}),flush=True)
if __name__=='__main__':
 with (EXP/'REPORT.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
