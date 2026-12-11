"""Expand source-verified correction demonstrations using FIT questions only."""
import argparse, concurrent.futures, hashlib, importlib.util, json
from systems.b268_dual_verified_cached_solver.data import ROOT, SOURCE, BANK
from systems.b156_native_source_clean_policy.native import read, write, atomic
from systems.b263_source_checked_recovery.run import SYSTEM as SOURCE_SYSTEM, content
HERE = ROOT / 'experiments/b269_teacher_correction_coverage'
GEN_SYSTEM = 'Create one concise, fully supported, complete document-QA training answer from the supplied original images and retrieved source passages. The supplied drafts can contain errors. Use the known TRAINING reference only to check every requested part; it is not a source for extra factual assertions. Bind numbers to their exact row, column, method, unit, date and condition. Avoid unnecessary numerical examples, background, or reasoning narration. Preserve every requested answer item. Do not invent an answer if the actual sources cannot establish it. Return JSON: source_answerable:boolean, answer:string, support:list of objects with source_id and a short exact source quotation (or a precise visible table/figure binding). Do not write a critique of the drafts.'

def prepare():
    old = {r['id'] for r in read(ROOT/'experiments/b268_dual_verified_cached_solver/data/q3.jsonl') if r['split']=='fit' and not r['intervention']}
    labels = {f:{r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(f+'.jsonl')) if r['split']=='fit'} for f in ['q3','q35']}
    gold = {r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')}
    rows = read(SOURCE/'splits/fit/generation.jsonl')
    selected = []
    for stratum in ['prose','figure_or_table']:
        available = [r for r in rows if r['stratum']==stratum and r['id'] not in old and any(not all(labels[f][r['id']]['grades']['joint']) for f in ['q3','q35'])]
        available.sort(key=lambda r: hashlib.sha256(('teacher-correction-coverage269'+r['id']).encode()).hexdigest())
        used = set()
        for r in available:
            if r['source_group_id'] in used:
                continue
            used.add(r['source_group_id'])
            drafts = {}
            for f in ['q3','q35']:
                state = json.loads((BANK/'states/fit'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())
                drafts[f] = state['joint_answer']
            selected.append(dict(r, reference=gold[r['id']]['reference_answer'], drafts=drafts, primary_draft_grades={f:labels[f][r['id']]['grades']['joint'] for f in ['q3','q35']}))
            if len(used)==32:
                break
        assert len(used)==32, (stratum,len(used))
    assert len(selected)==64
    caldocs = {r['source_group_id'] for r in read(SOURCE/'splits/calibration/generation.jsonl')}
    assert not caldocs & {r['source_group_id'] for r in selected}
    write(HERE/'INPUTS.jsonl', selected)
    atomic(HERE/'PROTOCOL.json', dict(fit_questions=64, unique_source_papers=len({r['source_group_id'] for r in selected}), human_prose=32, public_synthetic_figure_or_table=32, excludes_prior_128_question_supervision_panel=True, no_new_questions=True, no_evaluation_record_inputs=True, teacher_offline_only=True, target_requires_reference_and_source_checks=True, no_target_truncation=True, source_teacher_not_human_gold=True, reason='B268 EDIT continuations failed quality; improve source-grounded correction supervision before another gate.', generation_system=GEN_SYSTEM, source_system=SOURCE_SYSTEM))

def judge(args):
    spec = importlib.util.spec_from_file_location('judge269', ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py')
    mod = importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    endpoint = 'http://127.0.0.1:8000/v1/chat/completions'
    def post(system, user, cap):
        payload = mod.post(endpoint, dict(model='Qwen3.5-27B', messages=[dict(role='system',content=system),dict(role='user',content=user)], temperature=0, max_tokens=cap, chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type='json_object')))
        choice = payload['choices'][0]
        try: value = json.loads(choice['message']['content'])
        except (json.JSONDecodeError,TypeError): value = {}
        if not isinstance(value,dict):value={}
        return dict(value=value, raw=choice['message']['content'], finish_reason=choice['finish_reason'], usage=payload.get('usage'))
    def one(r):
        folder = HERE/'records'/r['id']; dest = folder/'COMPLETE.json'
        if dest.exists():
            return
        anonymous = sorted(set(r['drafts'].values()),key=lambda t:hashlib.sha256(t.encode()).hexdigest())
        request = dict(r, candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(anonymous)])
        genpath = folder/'generation.json'
        if genpath.exists(): generated = json.loads(genpath.read_text())
        else:
            generated = post(GEN_SYSTEM, content(request), 1024);atomic(genpath,generated)
        value = generated['value']; target = value.get('answer')
        if generated['finish_reason']!='stop' or value.get('source_answerable') is not True or not isinstance(target,str) or not target.strip():
            atomic(dest,dict(id=r['id'],candidate_available=False,reason='No complete source-supported teacher candidate'));return
        target = target.strip()
        primarypath = folder/'primary.json'
        if primarypath.exists(): primary = json.loads(primarypath.read_text())
        else:
            prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+target
            primary=post(mod.SYSTEM,prompt,128);atomic(primarypath,primary)
        texts=sorted(set([target,*r['drafts'].values()]),key=lambda t:hashlib.sha256(t.encode()).hexdigest())
        sourcepath=folder/'source.json'; source_request=dict(r,candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)])
        if sourcepath.exists(): source=json.loads(sourcepath.read_text())
        else: source=post(SOURCE_SYSTEM,content(source_request),768);atomic(sourcepath,source)
        atomic(dest,dict(id=r['id'],candidate_available=True,target=target,primary=primary,source=source,candidates=source_request['candidates'],teacher_not_independent_human=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one,read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards]))

def build():
    from transformers import AutoTokenizer
    from systems.b269_teacher_correction_coverage.source_validation import candidate_validity
    tokenizers={f:AutoTokenizer.from_pretrained(str(ROOT.parent/'models'/m),local_files_only=True) for f,m in [('q3','Qwen-Qwen3-VL-2B-Instruct'),('q35','Qwen-Qwen3.5-2B')]}
    accepted=[];audit=dict(cases=0,candidates=0,dual_verified=0,rejected=0)
    for r in read(HERE/'INPUTS.jsonl'):
        v=json.loads((HERE/'records'/r['id']/'COMPLETE.json').read_text());audit['cases']+=1
        if not v['candidate_available']:audit['rejected']+=1;continue
        audit['candidates']+=1;target=v['target'];values=v['source']['value'].get('candidates',[])
        if not isinstance(values,list) or not all(isinstance(x,dict) for x in values):audit['rejected']+=1;continue
        byid={x.get('id'):x for x in values};bytext={x['text']:byid.get(x['id'],{}) for x in v['candidates']};source=bytext.get(target,{})
        ids={x['id'] for x in v['candidates']};sources={p['id'] for p in r['candidate_pages']}|{c['chunk_id'] for c in r['policy_chunks']};texts={p['id']:p['text'] for p in v['candidates']}
        validity=candidate_validity(v['source']['value'],v['source']['finish_reason'],v['candidates'],sources)
        target_id=next(x['id'] for x in v['candidates'] if x['text']==target);valid=validity[target_id]
        primary=v['primary'];good=primary['finish_reason']=='stop' and all(primary['value'].get(k) is True for k in ['correct','factually_correct','complete']) and valid and source.get('label_valid') is True and all(source.get(k) is True for k in ['correct','factually_correct','complete'])
        if not good:audit['rejected']+=1;continue
        fit={f:len(tok.encode('\n'+target,add_special_tokens=False))+2<=512 for f,tok in tokenizers.items()}
        source_labels={}
        for family,text in r['drafts'].items():
            own_id=next(x['id'] for x in v['candidates'] if x['text']==text);source_labels[family]=dict(bytext.get(text,{}),annotation_schema_valid=validity[own_id])
        accepted.append(dict(r,target=target,source_draft_labels=source_labels,target_fits=fit,verification_record=str(HERE/'records'/r['id']/'COMPLETE.json')));audit['dual_verified']+=1
    write(HERE/'ACCEPTED.jsonl',accepted);atomic(HERE/'RESULTS.json',dict(audit=audit,independent_candidate_schema_validation=True,target_reference_and_own_source_requirements_unchanged=True,teacher_not_independent_human=True,no_student_quality_or_cost_claim=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','build']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);args=p.parse_args();judge(args) if args.phase=='judge' else globals()[args.phase]()
