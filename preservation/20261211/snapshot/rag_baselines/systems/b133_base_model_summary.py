#!/usr/bin/env python3
"""Maintain a comparable four-system summary of all full-benchmark base-model tables."""
from __future__ import annotations
import json,re
from pathlib import Path
from decimal import Decimal
from html import escape
from systems.b126_b116_text_supplement.run import ROOT,load,metrics,atomic
TARGET=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
OUT=ROOT/'analysis/base_model_summary'
COMMON=['Base direct','B116 visual-only','VisDoM — base reader','B116 + text']
LABEL={'Base direct':'Base','B116 visual-only':'B116 visual','VisDoM — base reader':'VisDoM','B116 + text':'B116 + text'}
TEXT_RAG_READY=(ROOT/'experiments/b136_text_only_rag/READY.json').exists()
if TEXT_RAG_READY:
 COMMON.append('Text-only RAG')
 LABEL['Text-only RAG']='Text-only RAG'


FAMILY_ORDER=['Qwen','Gemma','SmolVLM','Ministral','InternVL']

def model_family(model):
 for prefix,family in [('Qwen','Qwen'),('Gemma','Gemma'),('SmolVLM','SmolVLM'),('Ministral','Ministral'),('InternVL','InternVL')]:
  if model.startswith(prefix):return family
 raise ValueError('Unknown model family: '+model)


def model_size(model):
 # Use the named parameter scale; Gemma E4B is an effective-size label.
 match=re.search(r'(?:-|E)([0-9]+(?:\.[0-9]+)?)B(?: \(B47 trained\))?$',model)
 if not match:raise ValueError('Unknown model size: '+model)
 return Decimal(match.group(1))

def render_summary(summary):
 for row in summary:row['model_family']=model_family(row['model'])
 summary.sort(key=lambda r:(FAMILY_ORDER.index(r['model_family']),model_size(r['model']),r['model']))
 lines=['## Cross-model summary: base and B47-trained models','',
 'Score = (Strict + Factual + Complete) / 3 on all 2,271 questions. Best and worst are selected from four corresponding systems: direct, B116 visual-only, VisDoM, and B116 + text. The two rows marked “B47 trained” use B47 direct and VisDoM with the B47 reader; their B116 systems use a B47 draft with base B82 evidence roles and a base solver. For these two rows, the Base → best column uses B47 direct as its baseline, and VisDoM deltas use VisDoM with the B47 reader. Other rows use untrained base models throughout. Models are grouped by family, with rows ordered by ascending named model size within each family. Gemma E4B denotes effective size (approximately 8B including embeddings). Deltas are **percentage points (pp)** calculated from displayed averages. “Best proposed” selects only between B116 visual-only and B116 + text. Empty answers count as failures; 200-question pilots are excluded.','',
 '<table>','<thead>','<tr><th>Model family</th><th>Model name</th><th>Best system (score)</th><th>Worst system (score)</th><th>Base → best Δ (pp)</th><th>VisDoM → best Δ (pp)</th><th>VisDoM → best proposed Δ (pp)</th></tr>','</thead>']
 if TEXT_RAG_READY:
  lines[2]=lines[2].replace('four corresponding systems: direct, B116 visual-only, VisDoM, and B116 + text','five corresponding systems: visual direct, Text-only RAG, B116 visual-only, VisDoM, and B116 + text')
  lines[2]+=' Text-only RAG uses the original question with five fixed BM25 chunks and one direct answer call capped at 256 tokens, matching the visual direct answer cap. The trained rows use B47 for their text-only reader.'
 for family in FAMILY_ORDER:
  rows=[r for r in summary if r['model_family']==family]
  if not rows:continue
  lines.append('<tbody>')
  for i,r in enumerate(rows):
   cells=['<tr>']
   if i==0:cells.append('<th rowspan="{}" scope="rowgroup" style="vertical-align: middle;">{}</th>'.format(len(rows),escape(family)))
   cells.extend('<td>'+escape(value)+'</td>' for value in [r['model'],r['best_system']+' ('+r['best_score']+'%)',r['worst_system']+' ('+r['worst_score']+'%)'])
   cells.extend('<td align="right">{:+.2f}</td>'.format(Decimal(r[key])) for key in ['base_to_best_pp','visdom_to_best_pp','visdom_to_best_proposed_pp'])
   cells.append('</tr>');lines.append(''.join(cells))
  lines.append('</tbody>')
 parser_fixed=(ROOT/'experiments/b134_visdom_parser_fix/READY.json').exists()
 caveat=('Ministral VisDoM uses corrected Markdown parsing and regenerated fusion from cached readers; its original failed-format score is preserved in the parser audit.' if parser_fixed else 'Ministral’s current VisDoM score includes final-answer extraction failures; corrected fusion and judging are in progress.')
 lines+=['</table>','','InternVL3.5 results remain affected by repetitive generation and extraction failures. '+caveat,'']
 return '\n'.join(lines)

def main():
 OUT.mkdir(exist_ok=True);original=TARGET.read_text();text=original;ledger={}
 # The old generic VisDoM reference stores judges separately from predictions.
 # Validate these two rows explicitly rather than relying on sibling-directory lookup.
 for f,title in [('q3','Qwen3-VL-2B'),('q35','Qwen3.5-2B')]:
  exp=ROOT/'experiments/b106_visdom_generic_prompt_2271/evaluation';pred=load(exp/f/'records');j=load(exp/'judgments'/f,'question_id');assert len(pred)==len(j)==2271 and set(pred)==set(j)
  empty=[]
  for q,p in pred.items():
   if not isinstance(p.get('answer'),str) or not p['answer'].strip():
    empty.append(q);j[q]['judge_before_empty_answer_guard']=dict(j[q]['judge']);j[q]['validation_override']='empty_answer';j[q]['judge']={k:False for k in ['correct','factually_correct','complete']}
  s=metrics(j.values());ledger[title]={'source':str(exp),'empty_ids':empty,'scores':s}
  heading='### Base-only comparison: '+title;start=text.index(heading);end=text.find('\n### ',start+1)
  if end<0:end=len(text)
  block=text[start:end];lines=block.splitlines();changed=False
  for i,line in enumerate(lines):
   if line.startswith('| VisDoM — base reader |'):
    cells=[c.strip() for c in line.strip('|').split('|')];cells[3:]=['{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete']]+['{:.2f}%'.format(s['average'])];lines[i]='| '+' | '.join(cells)+' |';changed=True;break
  assert changed,title
  text=text[:start]+'\n'.join(lines)+text[end:]
 if TEXT_RAG_READY:
  from systems.b136_text_only_rag.report import merge_tables
  text=merge_tables(text)
 # Parse matched base-only tables; trained rows are added separately.
 base=text.split('## Organized comparison: trained B47 with prompt-based supporting roles')[0]
 headings=list(re.finditer(r'^#{2,3} Base-only comparison: (.+)$',base,re.M));summary=[]
 for index,m in enumerate(headings):
  block=base[m.end():headings[index+1].start() if index+1<len(headings) else len(base)]
  scores={}
  for line in block.splitlines():
   if not line.startswith('|'):continue
   cells=[c.strip().strip('*') for c in line.strip('|').split('|')]
   if len(cells)==7 and cells[0] in COMMON:scores[cells[0]]=Decimal(cells[-1].rstrip('%'))
  assert set(scores)==set(COMMON),(m[1],scores)
  best=max(COMMON,key=lambda a:scores[a]);worst=min(COMMON,key=lambda a:scores[a]);proposed=max(['B116 visual-only','B116 + text'],key=lambda a:scores[a])
  summary.append({'model':m[1],'best_system':LABEL[best],'best_score':str(scores[best]),'worst_system':LABEL[worst],'worst_score':str(scores[worst]),
   'best_proposed_system':LABEL[proposed],'best_proposed_score':str(scores[proposed]),'visdom_to_best_proposed_pp':str(scores[proposed]-scores['VisDoM — base reader']),
   'base_to_best_pp':str(scores[best]-scores['Base direct']),'visdom_to_best_pp':str(scores[best]-scores['VisDoM — base reader'])})
 assert len(summary)==12 and len({r['model'] for r in summary})==12,len(summary)
 # Matched trained counterparts; keep the same four-system comparison pool.
 for title in ['Qwen3-VL-2B','Qwen3.5-2B']:
  heading='### B47-based comparison: '+title
  start=text.index(heading);end=text.find('\n### ',start+1)
  block=text[start:end if end>=0 else len(text)]
  mapping={'B47 direct':'Base direct','VisDoM — B47 reader':'VisDoM — base reader',
    'B116 visual-only: B47 draft + base B82':'B116 visual-only','B116 + text: B47 draft + base B82':'B116 + text'}
  if TEXT_RAG_READY:mapping['Text-only RAG']='Text-only RAG'
  scores={}
  for line in block.splitlines():
   if not line.startswith('|'):continue
   cells=[c.strip() for c in line.strip('|').split('|')]
   if len(cells)==7 and cells[0] in mapping:scores[mapping[cells[0]]]=Decimal(cells[-1].rstrip('%'))
  assert set(scores)==set(COMMON),(title,scores)
  best=max(COMMON,key=lambda a:scores[a]);worst=min(COMMON,key=lambda a:scores[a]);proposed=max(['B116 visual-only','B116 + text'],key=lambda a:scores[a])
  trained_label={**LABEL,'Base direct':'B47 direct','VisDoM — base reader':'VisDoM (B47 reader)'}
  summary.append({'model':title+' (B47 trained)','training':'B47; B116 supporting roles remain base',
   'best_system':trained_label[best],'best_score':str(scores[best]),'worst_system':trained_label[worst],'worst_score':str(scores[worst]),
   'best_proposed_system':trained_label[proposed],'best_proposed_score':str(scores[proposed]),'visdom_to_best_proposed_pp':str(scores[proposed]-scores['VisDoM — base reader']),
   'base_to_best_pp':str(scores[best]-scores['Base direct']),'visdom_to_best_pp':str(scores[best]-scores['VisDoM — base reader'])})
 content=render_summary(summary);start='<!-- BASE MODEL SUMMARY START -->';end='<!-- BASE MODEL SUMMARY END -->';new=start+'\n\n'+content+'\n'+end+'\n\n'
 if start in text:
  a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+new.rstrip('\n')+text[b:]
 else:
  anchor='## Organized comparison: base models only';assert anchor in text;text=text.replace(anchor,new+anchor,1)
 note='Scoring validation for the base-only comparisons: empty final answers are failures; original raw judge files are preserved. Historical detailed sections below retain their previously recorded scores.'
 if note not in text:
  anchor='## Organized comparison: base models only';text=text.replace(anchor,note+'\n\n'+anchor,1)
 backup=OUT/'TABLE_BEFORE_SUMMARY.md'
 if not backup.exists():backup.write_text(original)
 tmp=TARGET.with_suffix('.summary.tmp');tmp.write_text(text);tmp.replace(TARGET)
 atomic(OUT/'SUMMARY.json',{'metric':'mean of strict, factual, complete percentages','scope':('five' if TEXT_RAG_READY else 'four')+' corresponding systems; 12 base and 2 B47-trained rows; full2271','rows':summary,'old_2b_visdom_validation':ledger})
 (OUT/'SUMMARY.md').write_text(content);print(content)

if __name__=='__main__':
 import fcntl
 with (ROOT/'experiments/RESULT_TABLE_UPDATE.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
