"""Larger source-pool development check of a frozen training-only controller.

This collects controls too: its cold/counterfactual generation times are not
conditional serving costs. No reference or grade enters any reader/policy call.
"""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b276_unanchored_cached_choice.run import capture,score,FAMILIES
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
SOURCE=ROOT/'experiments/b156_native_source_clean_policy'
BANK=ROOT/'experiments/b194_joint_reuse_value'
PARENT=ROOT/'experiments/b281_baseline_protected_source_probe'
HEADS=ROOT/'experiments/b280_antisymmetric_source_probe/heads'
HERE=ROOT/'experiments/b282_frozen_source_pool_check'

class Policy:
    def __init__(self,family):
        self.config=json.loads((HERE/'deployment'/(family+'.json')).read_text())
        with np.load(self.config['head']) as values:self.coefficients=values['coefficients'];self.scales=values['scales']
    def decide(self,reader,prefix,question,joint,text):
        if self.config['static']:return dict(choose_text=self.config['default']=='text',compiled_static=True,scores={},predicted_delta=None)
        layers=reader.model.model.language_model.layers;modules={'middle':layers[len(layers)//2-1],'late':layers[3*len(layers)//4-1],'final':reader.norm};hidden={};vectors={k:[] for k in modules};handles=[];scores={}
        def hook(tag):
            def capture_state(module,inputs,output):
                x=output[0] if isinstance(output,tuple) else output;hidden[tag]=x[0,-1].detach().float().cpu().numpy().copy()
            return capture_state
        for tag,module in modules.items():handles.append(module.register_forward_hook(hook(tag)))
        try:
            for order,a,b in [('joint_first',joint,text),('text_first',text,joint)]:
                scores[order]=score(reader,prefix,question,a,b)
                for tag in modules:vectors[tag].append(hidden[tag])
        finally:
            for handle in handles:handle.remove()
        start=time.perf_counter();x=np.concatenate([(v[0].astype('float64')-v[1].astype('float64'))/s for v,s in zip(vectors.values(),self.scales)]+[np.ones(1)]);prediction=x@self.coefficients;value=float(prediction.mean())*(-1 if self.config['default']=='text' else 1);switch=value>self.config['override_threshold'];take=(self.config['default']=='text')!=switch
        return dict(choose_text=bool(take),compiled_static=False,scores=scores,predicted_delta=prediction.tolist(),override_score=value,overrode_default=bool(switch),head_cpu_seconds=time.perf_counter()-start)

def prepare():
    rows=read(SOURCE/'splits/calibration/generation.jsonl');assert len(rows)==128
    fit=read(SOURCE/'splits/fit/generation.jsonl')
    def docs(r):return {r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']}
    train_docs=set().union(*(docs(r) for r in fit));cal_docs=set().union(*(docs(r) for r in rows));assert not train_docs&cal_docs
    assert all(not {'reference','reference_answer','gold_answer','answer'}&r.keys() for r in rows);write(HERE/'INPUTS.jsonl',rows)
    gold=read(SOURCE/'splits/calibration/diagnostic.jsonl');write(HERE/'DIAGNOSTIC.jsonl',gold)
    for family in FAMILIES:
        parent=json.loads((PARENT/'policies'/(family+'.json')).read_text());weights=HEADS/family/'weights.npz';minimal={k:parent[k] for k in ['default','override_threshold','static','head']};minimal['head_sha256']=hashlib.sha256(weights.read_bytes()).hexdigest();atomic(HERE/'deployment'/(family+'.json'),minimal)
    atomic(HERE/'PROTOCOL.json',dict(questions=128,models=FAMILIES,policy='FrozenB281 profile, threshold andB280 source-conditioned heads. Runtime configuration has no stored question decisions or grades.',corpus='Existing native calibration source pool, wholly disjoint from FIT documents including retrieval distractors. This pool has prior policy studies; it is development, not fresh confirmation.',no_new_weight_updates=True,no_calibration_threshold_updates=True,controls=['Neutral joint reader','Independent text reader with identical scoped passages','Visual-priority joint reader','Unchanged five-call visual refinement'],same_pixels_caps_and_retrieval=True,compiled_static_policy_does_not_need_joint_actor_or_queries_at_deployment=True,controls_always_generated_for_quality_comparison_only=True,no_actual_warm_serving_claim=True))
    audit={}
    # Validate deployment's row-wise math against every frozen saved decision.
    for family in FAMILIES:
        policy=Policy(family);decisions=json.loads((PARENT/'policies'/(family+'.json')).read_text())['decisions'];max_error=0.
        expected={r['id']:r for r in json.loads((HEADS/family/'DECISIONS.json').read_text())}
        for r in decisions:
            p=ROOT/'experiments/b280_antisymmetric_source_probe/features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz')
            with np.load(p) as v:
                x=np.concatenate([(v[k][0].astype('float64')-v[k][1].astype('float64'))/s for k,s in zip(['middle','late','final'],policy.scales)]+[np.asarray([float(expected[r['id']]['native'])])])
            pred=x@policy.coefficients;max_error=max(max_error,float(np.max(np.abs(pred-expected[r['id']]['predicted_delta']))));value=pred.mean()*(-1 if policy.config['default']=='text' else 1);switch=False if policy.config['static'] else value>policy.config['override_threshold'];take=(policy.config['default']=='text')!=switch;assert bool(take)==r['choose_text'],'Deployment math changed frozen decision'
        audit[family]=dict(cases=len(decisions),all_frozen_decisions_reproduced=True,max_float64_difference=max_error,head_sha256=policy.config['head_sha256'])
    atomic(HERE/'DEPLOYMENT_MATH_AUDIT.json',audit)
    atomic(HERE/'FROZEN.json',dict(code_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),policies={f:hashlib.sha256((HERE/'deployment'/(f+'.json')).read_bytes()).hexdigest() for f in FAMILIES},inputs_sha256=hashlib.sha256((HERE/'INPUTS.jsonl').read_bytes()).hexdigest(),frozen_before_new_corpus_outputs=True))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE,VISUAL_PRIORITY
    reader=Reader(args.family,args.model);policy=Policy(args.family)
    for r in read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards]:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';path=HERE/'records'/args.family/name
        state=json.loads(path.read_text()) if path.exists() else dict(id=r['id'],family=args.family,source_group_id=r['source_group_id'],stages={},complete=False)
        if state['complete']:continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-70:return
        user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
        if 'text' not in state['stages']:state['stages']['text']=reader.generate(BASE,user,cap=512)[0];atomic(path,state)
        prefix=None
        if 'joint' not in state['stages']:
            if policy.config['static']:state['stages']['joint']=reader.generate(BASE,user,r['candidate_pages'],cap=512)[0]
            else:state['stages']['joint'],history,prefix=capture(reader,BASE,user,r['candidate_pages']);del history
            atomic(path,state)
        if 'decision' not in state:
            if not policy.config['static'] and prefix is None:_,prefix=prefix_only(reader,BASE,user,r['candidate_pages'])
            state['decision']=policy.decide(reader,prefix,r['question'],state['stages']['joint']['answer'],state['stages']['text']['answer']);state['policy_answer']=state['stages']['text' if state['decision']['choose_text'] else 'joint']['answer'];atomic(path,state)
        del prefix
        if args.family in ['q3','q35']:
            old=json.loads((BANK/'states/calibration'/args.family/name).read_text());assert old['complete'];state['priority_answer']=old['joint_answer'];state['full_answer']=old['reference_answer'] or old['joint_answer'];state['five_call_exact_bank_reuse']=True;state['empty_full_falls_back']=not bool(old['reference_answer'])
        else:
            def call(stage,system,text,pages=None,cap=512):
                if stage not in state['stages']:state['stages'][stage]=reader.generate(system,text,pages,cap=cap)[0];atomic(path,state)
                return state['stages'][stage]['answer']
            draft=call('priority',VISUAL_PRIORITY,user,r['candidate_pages']);search=call('search',PROMPTS['search'],'Original question: '+r['question'],cap=160);located=call('locate',PROMPTS['locate'],'Original question: '+r['question']+'\nEvidence request: '+search,r['candidate_pages'],192);ids=parse_page_ids(located,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']];ground=call('ground',PROMPTS['ground'],'Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in ids],320);solved=call('solve',BASE_SYSTEM,'Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground);parsed=answer(solved);state.update(priority_answer=draft,full_answer=parsed or draft,empty_full_falls_back=not bool(parsed))
        state.update(complete=True,not_a_warm_serving_measurement=True,no_reference_or_grade_in_policy=True);atomic(path,state);print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);args=p.parse_args();collect(args) if args.phase=='collect' else prepare()
