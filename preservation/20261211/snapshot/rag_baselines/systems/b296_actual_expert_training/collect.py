"""Complete the missing actual-expert TRAIN candidates, same235 sources.

R and fusion are unseen actor distributions in the first critic's fitting.
This collects their actual frozen-model answers, not synthetic paraphrases.
No held-source validation or evaluation question is included.
"""
import argparse,hashlib,json,os,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC,ACTORS,FAMILIES
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections,combine_prompt,final_answer
HERE=ROOT/'experiments/b296_actual_expert_training'

def prepare():
    rows=[r for r in read(CRITIC/'data/q3.jsonl') if r['split']=='fit'];assert len(rows)==235
    write(HERE/'INPUTS.jsonl',[{k:r[k] for k in ['id','question','candidate_pages','policy_chunks','curriculum','stratum','source_group_id']} for r in rows])
    gold={r['question_id']:r for r in read(ACTORS/'DIAGNOSTIC.jsonl')};write(HERE/'DIAGNOSTIC.jsonl',[gold[r['id']] for r in rows])
    atomic(HERE/'PROTOCOL.json',dict(contexts=235,families=FAMILIES,same_fitting_contexts_as_b292=True,no_new_questions_generated=True,no_validation_or_evaluation_sources=True,base_readers_frozen=True,actual_actors=['joint','text','refined','fusion'],joint_and_text='Exact existing B286 actual outputs.',refined='Existing native Qwen control reused only after joint/input/cap equality checks. Missing actual charts and Gemma controls collected unchanged.',fusion='Aligned-input shared-instruction VisDoM-style profile;512-token visual/text/final calls, same as B294.',planning_caps=dict(search=160,locate=192,ground=320,solve=512),purpose='Isolate missing actual-expert coverage before considering more synthetic questions or future-value prediction.',teacher_not_online=True,no_weight_updates_yet=True,not_a_new_evaluation=True,source_label_audit_required_before_training=True))

class Deadline(Exception):pass

def collect(a):
    from systems.b138_state_aware_cascade.runner import Reader
    reader=None;manager=None;checked_kinds=set()
    originals={r['id']:r for r in read(ROOT/'experiments/b156_native_source_clean_policy/splits/fit/generation.jsonl')}
    for row in read(HERE/'INPUTS.jsonl')[a.shard_index::a.num_shards]:
        stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/stem
        v=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,planning_stages={},fusion_stages={},complete=False)
        if v['complete']:continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        actors=json.loads((ACTORS/'records'/a.family/stem).read_text());draft=actors['arms']['joint']['answer'];text=actors['arms']['text']['answer']
        def call(bank,k,system,user,pages=None,cap=512):
            nonlocal reader,manager
            if k not in v[bank]:
                if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:raise Deadline()
                if reader is None:
                    reader=Reader(a.family,a.model)
                    if a.family in ['q3','q35']:
                        from systems.b249_component_graph_decode.graphs import Manager
                        manager=Manager(reader.model);manager.enable(True)
                kind='images' if pages else 'text'
                if manager is not None and kind not in checked_kinds:
                    # Verify the actual new reader prompt, not just an old
                    # benchmark prompt, before reusing its exact operator graph.
                    manager.enable(False);old_value=reader.generate(system,user,pages,cap=cap)[0]
                    manager.enable(True);new_value=reader.generate(system,user,pages,cap=cap)[0]
                    assert all(old_value[key]==new_value[key] for key in ['answer','input_tokens','output_tokens','max_tokens']), 'Execution optimization altered FIT QA'
                    checked_kinds.add(kind);v.setdefault('execution_preflight',[]).append(dict(kind=kind,stage=k,answer_sha256=hashlib.sha256(new_value['answer'].encode()).hexdigest(),input_and_output_tokens_identical=True,answer_byte_exact=True,not_an_unbiased_speed_comparison=True))
                    v[bank][k]=new_value
                else:v[bank][k]=reader.generate(system,user,pages,cap=cap)[0]
                v['collection_timing_not_matched_serving_cost']=True;v['exact_component_decode_graph']=manager is not None;atomic(dest,v)
            return v[bank][k]['answer']
        try:
            old=ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/stem
            if 'refined_answer' not in v and row['curriculum']=='native_fit' and old.exists():
                cached=json.loads(old.read_text());assert cached['joint_answer']==draft
                original=originals[row['id']];assert original['candidate_pages']==row['candidate_pages'] and original['policy_chunks']==row['policy_chunks']
                assert all(cached['stages'][k]['max_tokens']==cap for k,cap in [('search',160),('locate',192),('ground',320),('solve',512)])
                v.update(planning_stages=cached['stages'],refined_answer=cached['reference_answer'] or draft,exact_native_control_reused=True);atomic(dest,v)
            if 'refined_answer' not in v:
                search=call('planning_stages','search',PROMPTS['search'],'Original question: '+row['question'],cap=160)
                loc=call('planning_stages','locate',PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+search,row['candidate_pages'],192)
                ids=parse_page_ids(loc,[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
                g=call('planning_stages','ground',PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in ids],320)
                raw=call('planning_stages','solve',BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+g)
                v['refined_answer']=answer(raw) or draft;atomic(dest,v)
            old=ROOT/'experiments/b156_native_source_clean_policy/prefix/fit'/a.family/stem
            if 'visual' not in v['fusion_stages'] and row['curriculum']=='native_fit' and a.family in ['q3','gemma4_e4b'] and old.exists():
                cached=json.loads(old.read_text());assert cached['question']==row['question'] and cached['candidate_pages']==row['candidate_pages'] and cached['prefix']=='visual' and cached['generation']['max_tokens']==512
                v['fusion_stages']['visual']=cached['generation'];v['exact_native_visual_reused']=True;atomic(dest,v)
            visual=call('fusion_stages','visual','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages'])
            tr=call('fusion_stages','text','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])))
            fused=call('fusion_stages','fusion','',combine_prompt(row['question'],extract_sections(visual),extract_sections(tr)))
            v.update(answers=dict(joint=draft,text=text,refined=v['refined_answer'],fusion=final_answer(fused).strip()),complete=True,no_reference_or_target_id_seen_by_generation=True,actual_outputs_not_teacher_rewrites=True);atomic(dest,v)
            print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)
        except Deadline:return


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
