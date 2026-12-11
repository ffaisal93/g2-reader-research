"""Standalone Q+V+T baseline: one frozen-generator call, no source checker."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path
from systems.b349_updated_refine_suite import common as c

HERE=c.ROOT/'experiments/b355_joint_draft_baseline'


def prepare():
    for n in ['benchmark','timing','warm','teacher/primary','locks','runtime']:(HERE/n).mkdir(parents=True,exist_ok=True)
    for f in c.MODELS:
        for n in ['benchmark','timing','warm']:(HERE/n/f).mkdir(parents=True,exist_ok=True)
    (HERE/'INPUTS.jsonl').write_bytes((c.HERE/'INPUTS.jsonl').read_bytes())
    (HERE/'TIMING_INPUTS.jsonl').write_bytes((c.HERE/'TIMING_INPUTS.jsonl').read_bytes())
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    c.atomic(HERE/'PROTOCOL.json',dict(models=c.MODELS,questions=2271,timing_questions=64,
        method='One call with question + original five retrieved images + BGE@7 question-pool text chunks',
        system_prompt=VISUAL_PRIORITY,max_output_tokens=512,temperature=0,seed=0,thinking=False,
        source_checker=False,refinement=False,modality_fusion=False,adapter=False,
        answering='Return raw joint draft as final answer, with the same prompt as original Check-and-Refine joint drafting',
        evidence_inputs_sha256=c.sha(HERE/'INPUTS.jsonl'),timing_inputs_sha256=c.sha(HERE/'TIMING_INPUTS.jsonl'),
        warmup='Discard one exact joint call per worker; fresh calls for full quality and separate64 timing panel',
        start_after_current_gemma=True,implementation_sha256=c.sha(__file__),unix=time.time()))


def full(args):
    from systems.b329_split_vllm_critic.run import Split
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    f=args.family;pair=Split();pair.endpoint=args.endpoint
    rank=int(os.environ['SLURM_PROCID']);workers=int(os.environ['SLURM_NTASKS'])
    salt='355:'+os.environ['SLURM_JOB_ID']+':'+f+':'+str(rank)
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    assert protocol['evidence_inputs_sha256']==c.sha(HERE/'INPUTS.jsonl')
    def call(row,tag):
        pair.cache_salt=salt+':'+tag+':'+row['id']
        return pair.call(0,'joint',VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],512)
    rows=c.read(HERE/'INPUTS.jsonl')[rank::workers]
    warm=call(rows[0],'warm')
    warmfile=HERE/'warm'/f/(str(rank)+'.json')
    c.atomic(warmfile,dict(discarded=True,id=rows[0]['id'],result=warm))
    for phase,inputs in [('benchmark',rows),('timing',c.read(HERE/'TIMING_INPUTS.jsonl')[rank::workers])]:
        for row in inputs:
            dest=HERE/phase/f/c.stem(row)
            if dest.exists():continue
            result=call(row,phase)
            c.atomic(dest,dict(id=row['id'],dataset=row['dataset'],family=f,answer=result['answer'],trace=[result],
                wall_seconds=result['wall_seconds'],complete=True,source_checker=False,refinement=False,
                standalone_joint=True,warm_file=str(warmfile),warm_sha256=c.sha(warmfile),
                host=socket.gethostname(),job=os.environ['SLURM_JOB_ID']))
        assert all((HERE/phase/f/c.stem(r)).exists() for r in inputs)


def grade(args):
    from systems.b339_complete_model_suite.teacher import primary,primary_key
    from systems.b294_matched_fusion_control.grade import judge_module
    rows=c.read(HERE/'INPUTS.jsonl')[args.batch::2]
    gold={r['question_id']:r['reference_answer'] for r in c.read(c.HERE/'GOLD.jsonl')}
    system=judge_module().SYSTEM
    sources=[('b349_updated_refine_suite','benchmark_teacher/primary'),('b354_gemma_original_plus_visual','teacher/primary'),
             ('b339_complete_model_suite','teacher/primary'),('b347_visual_text_confirmation','teacher/primary')]
    def one(row):
        for f in c.MODELS:
            record=json.loads((HERE/'benchmark'/f/c.stem(row)).read_text());body=record['answer']
            path=HERE/'teacher/primary'/(primary_key(row,body)+'.json')
            with (HERE/'locks'/('grade_'+path.name+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if path.exists():continue
                prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]+'\nCandidate:\n'+body
                expected=hashlib.sha256((system+prompt).encode()).hexdigest()
                for exp,folder in sources:
                    src=c.ROOT/'experiments'/exp/folder/path.name
                    if not src.exists():continue
                    v=json.loads(src.read_text())
                    if v.get('prompt_sha256')==expected and v.get('finish_reason','stop')=='stop' and all(type(v.get('judge',{}).get(k)) is bool for k in c.KEYS):
                        os.link(src,path);break
                primary(args.endpoint,row,gold[row['id']],body,path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,rows))
    c.atomic(HERE/'teacher'/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))


def report():
    from systems.b339_complete_model_suite.teacher import primary_key
    import csv
    rows=c.read(HERE/'INPUTS.jsonl');models={};csvrows=[]
    lines=['# Standalone joint-draft baseline','',
        'One direct call receives the question, five retrieved page images and seven question-pool text chunks. '
        'The prompt and 512-token cap match original joint drafting. No checker, adapter, refinement or fusion runs. '
        'Quality uses the same frozen reference-conditioned judge on all 2,271 questions. '
        'Timing uses separate fresh calls on the same64-question panel after model warmup.', '',
        '| Model | N | Strict | Factual | Complete | Avg3 | Mean online seconds (64) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for f in c.MODELS:
        total=[0,0,0]
        for row in rows:
            r=json.loads((HERE/'benchmark'/f/c.stem(row)).read_text());assert r['standalone_joint'] and len(r['trace'])==1
            label=json.loads((HERE/'teacher/primary'/(primary_key(row,r['answer'])+'.json')).read_text())['judge']
            assert all(type(label[k]) is bool for k in c.KEYS)
            for j,k in enumerate(c.KEYS):total[j]+=int(label[k])
        values=[100*x/2271 for x in total];timing=[json.loads(p.read_text()) for p in (HERE/'timing'/f).glob('*.json')]
        assert len(timing)==64
        mean=statistics.mean(r['wall_seconds'] for r in timing)
        models[f]=dict(n=2271,percentages=values,avg3=sum(values)/3,timing_n=64,mean_online_seconds=mean)
        row=dict(model=c.MODELS[f]['name'],n=2271,strict=values[0],factual=values[1],complete=values[2],avg3=sum(values)/3,mean_online_seconds_64=mean)
        csvrows.append(row)
        lines.append('| '+row['model']+' | 2271 | '+' | '.join(f'{x:.2f}' for x in values+[row['avg3'],mean])+' |')
    c.atomic(HERE/'RESULTS.json',dict(complete=True,models=models,standalone_joint_baseline=True))
    with (HERE/'RESULTS.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    from systems.b349_updated_refine_suite.comparison import main as comparison
    comparison()


def launch_pool():
    nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
    assert len(nodes)==20
    processes=[];offset=0
    for f,model in c.MODELS.items():
        count=8 if f=='q3vl_32b' else 3;group=nodes[offset:offset+count];offset+=count
        pernode=8//model['tp'];env=os.environ.copy()
        env.update(BASE_FAMILY=f,FAMILY_INDEX=str(model['index']),SUITE_TP=str(model['tp']),MODEL_PATH=str(c.model_path(f)))
        cmd=['srun','--exclusive','--kill-on-bad-exit=1','--nodes='+str(count),'--nodelist='+','.join(group),
            '--ntasks='+str(count*pernode),'--ntasks-per-node='+str(pernode),'--gpus-per-task='+str(model['tp']),
            '--cpus-per-task='+str(56//pernode),'--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
        processes.append(subprocess.Popen(cmd,env=env))
    assert offset==20
    codes=[p.wait() for p in processes];assert all(x==0 for x in codes),codes


def dispatch():
    # This CPU job depends on completion of the current Gemma experiment.
    deadline=time.time()+6000
    with (c.ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        while True:
            fcntl.flock(lock,fcntl.LOCK_EX)
            output=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%P|%D'],text=True)
            used=sum(int(line.split('|')[1]) for line in output.splitlines() if line.split('|')[0]!='service')
            if used+22<=25:break
            fcntl.flock(lock,fcntl.LOCK_UN)
            if time.time()>deadline:raise TimeoutError('Waiting for requested25-GPU-node capacity')
            time.sleep(30)
        jobs={}
        def submit(phase,script,dependency=None):
            cmd=['sbatch','--parsable','--export=ALL,PHASE='+phase]
            if dependency:cmd+=['--dependency=afterok:'+dependency]
            cmd+=[str(HERE/'frontier'/script)]
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs[phase]=job;c.atomic(HERE/'JOBS.json',jobs)
            return job
        full=submit('pool','full.sbatch');grade=submit('grade','grade.sbatch',full);submit('report','cpu.sbatch',grade)
        print(json.dumps(jobs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','dispatch','pool','full','grade','report'])
    p.add_argument('--family');p.add_argument('--endpoint');p.add_argument('--batch',type=int,default=0);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='dispatch':dispatch()
    elif a.phase=='pool':launch_pool()
    elif a.phase=='full':full(a)
    elif a.phase=='grade':grade(a)
    else:report()
