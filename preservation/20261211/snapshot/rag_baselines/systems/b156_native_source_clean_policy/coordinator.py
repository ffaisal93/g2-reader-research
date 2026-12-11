"""Resume-safe development orchestration, with a global twenty-job ceiling."""
import fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path
from systems.b156_native_source_clean_policy.reserve import ROOT, HERE
from systems.b156_native_source_clean_policy.native import atomic, read, prepare

FRONTIER=HERE/'frontier';STATE=HERE/'COORDINATOR.json'
def call(args):
    value=subprocess.run(args,capture_output=True,text=True)
    if value.returncode:raise RuntimeError(args[0]+' failed: '+value.stderr.strip())
    return value.stdout.strip()

def queue():
    text=call(['squeue','-rh','-u','faisalf','-o','%i'])
    return text.splitlines() if text else []

def submit(name,script,count,extra=(),export=None):
    while True:
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if len(queue())+count<=20:
                cmd=['sbatch','--parsable','--partition=batch',*extra]
                if export:cmd+=['--export=ALL,'+','.join(k+'='+v for k,v in export.items())]
                job=call([*cmd,str(FRONTIER/script)]).split(';')[0]
                print(json.dumps(dict(submitted=name,job=job,queued_slots=count)),flush=True)
                return job
        time.sleep(15)

def active(job):
    # Slurm eventually purges completed IDs; querying one then returns an
    # "Invalid job id" error. The current user queue is authoritative here.
    job=str(job)
    return any(i==job or i.startswith(job+'_') for i in queue())

def main():
    HERE.mkdir(exist_ok=True);guard=(HERE/'coordinator.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(STATE.read_text()) if STATE.exists() else dict(jobs={},completed=[],phase='waiting_for_sources')
    def save():atomic(STATE,state)
    def run_phase(name,script,count,verify,extra=(),export=None):
        if name in state['completed']:return True
        if name not in state['jobs']:
            state['jobs'][name]=submit(name,script,count,extra,export);state['phase']=name;save()
        job=state['jobs'][name]
        if active(job):return False
        if not verify():
            accounting=call(['sacct','-n','-X','-j',str(job),'--format=State','--parsable2'])
            conditions=[line.split('|')[0].strip().split()[0].rstrip('+') for line in accounting.splitlines() if line.strip()]
            recoverable={'COMPLETED','TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL','CANCELLED'}
            # Never turn an application failure into a silent unlimited retry.
            # Short-job wall limits resume saved work; missing completed prefix
            # shards can also occur because their soft deadline leaves rows.
            retry=bool(conditions) and set(conditions)<=recoverable and (
                bool(set(conditions)&{'TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL'}) or
                (name in ['prefix','text_prefix'] and 'COMPLETED' in conditions))
            if retry:
                if name=='prefix':
                    # The entire previous array is terminal, so its temporary
                    # exclusive claims cannot have a live worker anymore.
                    claims=HERE/'prefix_claims'
                    if claims.exists():shutil.rmtree(claims)
                state.setdefault('resumed_attempts',[]).append(dict(phase=name,job=job,states=conditions,time=time.time(),reason='Resume only missing outputs or committed optimizer steps; no added epoch or replacement question'))
                del state['jobs'][name];state['phase']='resuming_'+name;save()
                print(json.dumps(dict(resuming_phase=name,prior_job=job,states=conditions)),flush=True)
                return False
            state['phase']='needs_inspection';state['failed_phase']=name;save()
            raise RuntimeError('Job ended without complete expected artifacts: '+name+' job '+job)
        state['completed'].append(name);save();return True
    while True:
        download_status=HERE/'DOWNLOAD_STATUS.json'
        if not download_status.exists() or not json.loads(download_status.read_text()).get('completed_pass'):
            state['phase']='completing_metadata_reserved_source_downloads';save();time.sleep(20);continue
        for group,ready,count in [('development','DEVELOPMENT_DOWNLOAD_READY.json',4),('confirmation','CONFIRMATION_DOWNLOAD_READY.json',2)]:
            barrier=HERE/'CACHE_WRITER_BARRIER.json'
            if barrier.exists() and active(json.loads(barrier.read_text())['job']):continue
            # Exact-version source artifacts only; the retired reservation had
            # no QA outputs, labels, or learned weights to reuse.
            reuse=json.loads((HERE/'SOURCE_CACHE_REUSE.json').read_text())
            old=Path(reuse['source_cache_root'])
            oldpdf={r['document_id']:r for r in read(old/'PDF_DOWNLOADS.jsonl')}
            for r in read(HERE/'PDF_DOWNLOADS.jsonl'):
                d=r['document_id']
                if d not in oldpdf or oldpdf[d]['sha256']!=r['sha256']:continue
                for kind in ['assets','embeddings','extraction']:
                    suffix=Path('all')/d if kind!='extraction' else Path(d)
                    source=old/kind/suffix;target=HERE/kind/suffix
                    if source.is_dir() and not target.exists():target.symlink_to(source,target_is_directory=True)
            manifest=HERE/'ingestion'/group/'pdf_manifest.jsonl'
            if (HERE/ready).exists() and not manifest.exists():prepare(group)
            if manifest.exists():
                count=json.loads((manifest.parent/'PREPARE.json').read_text())['shards']//8
                prefetch=HERE/'PREFETCH_JOB.json'
                if group=='development' and prefetch.exists() and active(json.loads(prefetch.read_text())['job']):
                    continue  # Avoid concurrent writes to a document extraction cache.
                rows=read(manifest)
                def indexed(rows=rows):
                    return all(all((HERE/'embeddings/all'/r['document']/('page_%04d.pt'%i)).exists() for i in range(r['pages'])) for r in rows)
                run_phase(group+'_index','index.sbatch',count,indexed,extra=['--array=0-'+str(count-1)],export={'GROUP':group})
        if 'development_index' in state['completed']:
            for split in ['fit','calibration']:
                run_phase(split+'_retrieve','retrieve.sbatch',1,
                    lambda s=split:(HERE/'splits'/s/'INGESTION_READY.json').exists(),export={'SPLIT':split})
        if 'confirmation_index' in state['completed']:
            run_phase('confirmation_retrieve','retrieve.sbatch',1,
                lambda:(HERE/'splits/confirmation/INGESTION_READY.json').exists(),export={'SPLIT':'confirmation'})
        if all(s+'_retrieve' in state['jobs'] for s in ['fit','calibration']) and 'prefix' not in state['jobs']:
            waiting=[state['jobs'][s+'_retrieve'] for s in ['fit','calibration'] if s+'_retrieve' not in state['completed']]
            dependency=['--dependency=afterok:'+':'.join(waiting)] if waiting else []
            missing=[i for i,f in enumerate(['q3','q35','gemma4_e4b']) if not all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)])]
            indices=[str(i) for i in range(15) if i//5 in missing]
            if indices:
                state['jobs']['prefix']=submit('prefix_waiting_for_inputs','prefix.sbatch',len(indices),extra=[*dependency,'--array='+','.join(indices)])
                state['phase']='prefix_queued_with_source_readiness_dependencies';save()
            elif 'prefix' not in state['completed']:
                state['completed'].append('prefix');save()
        if all(s+'_retrieve' in state['completed'] for s in ['fit','calibration']):
            def prefixes():
                return all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','q35','gemma4_e4b'])
            if 'prefix' in state['jobs']:
                complete_families={i for i,f in enumerate(['q3','q35','gemma4_e4b']) if all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)])}
                for item in call(['squeue','-rh','-u','faisalf','-o','%i|%T']).splitlines():
                    job,condition=item.split('|')
                    if condition=='PENDING' and job.startswith(state['jobs']['prefix']+'_') and int(job.rsplit('_',1)[1])//5 in complete_families:
                        call(['scancel',job]);print(json.dumps(dict(cancelled_redundant_pending_prefix=job,reason='All640 family prefixes already complete')),flush=True)
            run_phase('prefix','prefix.sbatch',15,prefixes)
        if all(s+'_retrieve' in state['completed'] for s in ['fit','calibration']):
            def text_prefixes():
                return all(len(list((HERE/'prefix_text'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','gemma4_e4b'])
            missing=[i for i,f in enumerate(['q3','gemma4_e4b']) if not all(len(list((HERE/'prefix_text'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)])]
            indices=[str(i) for i in range(4) if i//2 in missing]
            if indices or 'text_prefix' in state['jobs']:
                run_phase('text_prefix','text_prefix.sbatch',len(indices),text_prefixes,extra=['--array='+','.join(indices)] if indices else ())
            elif 'text_prefix' not in state['completed']:
                state['completed'].append('text_prefix');save()
        qwen_ready=all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','q35'])
        if all(name in state['completed'] for name in ['prefix','text_prefix']):
            run_phase('base_probe','probe.sbatch',3,lambda:all(len(list((HERE/'calibration_base'/f).glob('*.json')))==n for f,n in [('q3',256),('q35',128),('gemma4_e4b',256)]))
        if qwen_ready:
            from systems.b156_native_source_clean_policy.teacher import prepare as prepare_teacher
            tag='_root_sources'
            if all(name in state['completed'] for name in ['prefix','text_prefix']):
                # Once all inputs exist, a separate queued partial-label pass
                # serves no purpose: fold any exact completed labels into the
                # full pass. Let running label requests finish before reuse.
                prefetch=state['jobs'].get('teacher_prefetch')
                if prefetch:
                    for item in call(['squeue','-rh','-u','faisalf','-o','%i|%T']).splitlines():
                        job,condition=item.split('|')
                        if condition=='PENDING' and job.startswith(prefetch+'_'):call(['scancel',job])
                if (not prefetch or not active(prefetch)) and 'teacher_prefetch' not in state['completed']:
                    state['completed'].append('teacher_prefetch')
                    state['prefetch_folded_into_full_labels']=True;save()
            else:
                if not (HERE/'teacher'/('MAP'+tag+'.json')).exists():prepare_teacher(partial=True,tag=tag)
                def prefetched():
                    return all((HERE/'teacher'/kind/(r['uid']+'.json')).exists() for kind in ['primary','support'] for r in read(HERE/'teacher'/(kind+'_inputs'+tag+'.jsonl')))
                run_phase('teacher_prefetch','teacher.sbatch',4,prefetched,export={'INPUT_TAG':tag})
        if all(name in state['completed'] for name in ['prefix','text_prefix','teacher_prefetch']):
            from systems.b156_native_source_clean_policy.teacher import prepare as prepare_teacher,dataset
            if not (HERE/'teacher/MAP.json').exists():prepare_teacher()
            def labels():
                return all(len(list((HERE/'teacher'/name).glob('*.json')))==len(read(HERE/'teacher'/(name+'_inputs.jsonl'))) for name in ['primary','support'])
            repair=state.get('source_annotation_repair',{});shards=int(repair.get('shards',4))
            if run_phase('teacher','teacher.sbatch',shards,labels,extra=['--array=0-'+str(shards-1)],export={'NUM_SHARDS':str(shards),'SPAN_PREFLIGHT':'1' if repair else '0'}):
                if not (HERE/'data/AUDIT.json').exists():dataset()
                audit=json.loads((HERE/'data/AUDIT.json').read_text())
                if not all(audit['fit_class_counts'].values()):
                    state['phase']='supervision_class_sanity_failed_no_training_submitted';save();return
                if 'base_probe' in state['completed']:
                    candidate=ROOT/'experiments/b157_shared_source_encoder'
                    run_phase('shared_encoder_candidate',candidate/'frontier/train.sbatch',1,
                        lambda:(candidate/'checkpoint/TRAINING_RESULT.json').exists() and all(len(list((candidate/'calibration'/f).glob('*.json')))==n for f,n in [('q3',256),('q35',128),('gemma4_e4b',256)]))
                for family in (['q3','q35','gemma4_e4b'] if 'base_probe' in state['completed'] else []):
                    run_phase('train_'+family,'train.sbatch',1,
                        lambda f=family:(HERE/'checkpoints'/f/'adapter/TRAINING_RESULT.json').exists() and len(list((HERE/'calibration'/f).glob('*.json')))==(128 if f=='q35' else 256),
                        export={'FAMILY':family})
        if all('train_'+f in state['completed'] for f in ['q3','q35','gemma4_e4b']):
            if 'shared_encoder_candidate' not in state['completed']:save();time.sleep(20);continue
            from systems.b157_shared_source_encoder.report import main as compare_encoder
            if not (ROOT/'experiments/b157_shared_source_encoder/COMPONENT_COMPARISON.json').exists():compare_encoder()
            review=HERE/'DEVELOPMENT_CANDIDATE_REVIEW.json'
            if review.exists() and not json.loads(review.read_text()).get('resolved'):
                state['phase']='development_candidate_comparison_pending_fresh_test_untouched';save();return
            from systems.b156_native_source_clean_policy.calibrate import main as calibrate
            if not (HERE/'calibrated/SELECTION.json').exists():calibrate()
            selection=json.loads((HERE/'calibrated/SELECTION.json').read_text())
            if not all(v['selected']['enabled'] for v in selection['models'].values()):
                state['phase']='native_gate_has_zero_safe_exits_for_a_model_test_untouched';save();return
            for split,n in [('calibration',128),('confirmation',200)]:
                base=HERE/('calibration_serving' if split=='calibration' else 'confirmation')
                if split=='confirmation':
                    result=HERE/'calibration_serving/RESULTS.json'
                    if not result.exists():break
                    if not json.loads(result.read_text())['all_model_point_targets_met']:
                        state['phase']='measured_native_calibration_failed_test_untouched';save();return
                    if not (HERE/'splits/confirmation/INGESTION_READY.json').exists():break
                    if not (HERE/'frozen/FINAL_FREEZE.json').exists():
                        from systems.b156_native_source_clean_policy.freeze import main as freeze
                        freeze()
                ready=True
                # Keep the same twenty nodes/shards, with shorter requests for
                # the faster families so Slurm can backfill them independently.
                groups=[('q3','0-5',6,12 if split=='calibration' else 15),
                        ('q35','6-11',6,15 if split=='calibration' else 20),
                        ('gemma4_e4b','12-19',8,20 if split=='calibration' else 30)]
                for family,indices,count,minutes in groups:
                    done=run_phase(split+'_serving_'+family,'serve.sbatch',count,
                        lambda f=family,base=base,n=n:len(list((base/'timing'/f).glob('*.json')))==n,
                        extra=['--array='+indices,'--time=00:%02d:00'%minutes],export={'SPLIT':split})
                    ready=ready and done
                if ready:
                    from systems.b156_native_source_clean_policy.report import prepare as prepare_report,report
                    if not (base/'canonical/MANIFEST.json').exists():prepare_report(split)
                    def graded(base=base):
                        m=json.loads((base/'canonical/MANIFEST.json').read_text())
                        p=json.loads((base/'paired/MANIFEST.json').read_text())
                        return all((base/'canonical/judgments'/('anonymous__'+u+'.json')).exists() for u in m['missing']) and all((base/'paired/judgments'/(u+'.json')).exists() for u in p['missing'])
                    if run_phase(split+'_grades','grade.sbatch',4,graded,export={'SPLIT':split}):
                        if not (base/'RESULTS.json').exists():report(split)
                        if split=='confirmation':
                            state['phase']='confirmation_complete';state['success_demonstrated']=json.loads((base/'RESULTS.json').read_text())['success_demonstrated'];save();return
        from systems.b152_repair_coverage.workflow import route_own
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            # Do not occupy an alternate-partition pending slot with a prefix
            # whose prerequisites still need that partition to run.
            routable=[job for name,job in state['jobs'].items() if name!='prefix' or all(s+'_retrieve' in state['completed'] for s in ['fit','calibration'])]
            source_jobs=[job for name,job in state['jobs'].items() if name in ['prefix','text_prefix'] and name not in state['completed']]
            queued_sources=any(any(item.split('|')[0].startswith(j+'_') for j in source_jobs) and item.endswith('|PENDING') for item in call(['squeue','-rh','-u','faisalf','-o','%i|%T']).splitlines())
            if queued_sources:routable=source_jobs
            route_own(routable)
        save();time.sleep(20)

if __name__=='__main__':main()
