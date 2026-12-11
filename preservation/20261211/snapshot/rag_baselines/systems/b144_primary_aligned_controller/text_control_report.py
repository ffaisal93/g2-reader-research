"""Score an additional text-only control without changing the frozen policy."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from systems.b138_state_aware_cascade.canonical import key
from systems.b144_primary_aligned_controller.grade import EXP,FAMILIES
from systems.b144_primary_aligned_controller.report import reduction_interval
KEYS=['correct','factually_correct','complete']
def prepare():
    refs={r['question_id']:r for r in map(json.loads,(EXP/'data/test/diagnostic.jsonl').read_text().splitlines())};base=EXP/'confirmation/text_control_canonical';(base/'records').mkdir(parents=True,exist_ok=True);(base/'judgments').mkdir(exist_ok=True);jobs={}
    for f in FAMILIES:
        files=list((EXP/'confirmation/text_control'/f).glob('*.json'));assert len(files)==len(refs),(f,len(files))
        for path in files:
            r=json.loads(path.read_text());uid=key(r['id'],r['answer']);jobs[uid]={'question_id':uid,'question':refs[r['id']]['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':refs[r['id']]['dataset']};(base/'records'/(uid+'.json')).write_text(json.dumps({'id':uid,'answer':r['answer']})+'\n');dest=base/'judgments'/('anonymous__'+uid+'.json');prior=EXP/'confirmation/canonical/judgments'/dest.name
            if prior.exists() and not dest.exists():dest.symlink_to(prior)
    (base/'diagnostic.jsonl').write_text(''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)));missing=[k for k in jobs if not (base/'judgments'/('anonymous__'+k+'.json')).exists()];(base/'MANIFEST.json').write_text(json.dumps({'requests':len(jobs),'missing':missing,'controller_unchanged':True,'exact_answer_cache_hits':len(jobs)-len(missing)},indent=2)+'\n');print(json.dumps({'text_control_unique_answers':len(jobs),'missing':len(missing)}),flush=True);return len(missing)

def report():
    result=json.loads((EXP/'confirmation/RESULTS.json').read_text());rows=list(map(json.loads,(EXP/'data/test/generation.jsonl').read_text().splitlines()));groups=[r['source_group_id'] for r in rows];lines=['# Adaptive continuation pilot with single-call controls','','81 source/image-disjoint original-style questions. VLM weights and controller choices are frozen. All token caps and CPU/feature overhead are recorded in the native serving traces.','','| Model | Method | Strict correctness | Factual correctness | Completeness | Average | GPU-service seconds | Returned-response seconds |','|---|---|---:|---:|---:|---:|---:|---:|']
    for f in FAMILIES:
        records={r['id']:r for r in map(lambda p:json.loads(p.read_text()),(EXP/'confirmation/text_control'/f).glob('*.json'))};s=[];a=[]
        for r in rows:
            v=records[r['id']];j=json.loads((EXP/'confirmation/text_control_canonical/judgments'/('anonymous__'+key(r['id'],v['answer'])+'.json')).read_text())['judge'];s.append([float(j[k]) if v['answer'].strip() else 0. for k in KEYS]);native=json.loads((EXP/'confirmation/timing'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());j=json.loads((EXP/'confirmation/canonical/judgments'/('anonymous__'+key(r['id'],native['adaptive']['answer'])+'.json')).read_text())['judge'];a.append([float(j[k]) if native['adaptive']['answer'].strip() else 0. for k in KEYS])
        s=np.asarray(s);a=np.asarray(a);m=100*s.mean(0);point={'strict':float(m[0]),'factual':float(m[1]),'complete':float(m[2]),'average':float(m.mean()),'gpu_seconds':float(np.mean([records[r['id']]['gpu_seconds'] for r in rows])),'response_seconds':float(np.mean([records[r['id']]['response_seconds'] for r in rows])),'started_calls':1,'cpu_gate_seconds':0.};model=result['models'][f];model['methods']['text_only_512']=point;model['comparison']['text_only_512']={'delta_strict_factual_complete_pp':(100*(a-s).mean(0)).tolist(),'gpu_reduction_percent':100*(1-model['methods']['adaptive']['gpu_seconds']/point['gpu_seconds']),'response_reduction_percent':100*(1-model['methods']['adaptive']['response_seconds']/point['response_seconds'])};reference=np.array([model['methods']['always_reference'][k] for k in ['strict','factual','complete']]);model['text_only_meets_full_reference_point_quality']=bool(np.all(m-reference>=-1))
        for name in ['matched_first_reader','direct_512','text_only_512','always_reference','early_only','adaptive']:
            v=model['methods'][name];lines.append('| {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f}% | {:.3f} | {:.3f} |'.format(f,name,v['strict'],v['factual'],v['complete'],v['average'],v['gpu_seconds'],v['response_seconds']))
    result['additional_text_control']='Same original-question BM25 top5, one answer-only512-token generation, no images, no head. Core primary scores and declared pass criteria are unchanged.';(EXP/'confirmation/RESULTS_WITH_TEXT_CONTROL.json').write_text(json.dumps(result,indent=2)+'\n');(EXP/'confirmation/RESULTS_WITH_TEXT_CONTROL.md').write_text('\n'.join(lines)+'\n');print(json.dumps({f:{'text_only':v['methods']['text_only_512'],'text_only_meets_full_quality':v['text_only_meets_full_reference_point_quality']} for f,v in result['models'].items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.report:report()
