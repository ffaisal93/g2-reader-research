"""Run short resumable training and shard ready-reader checks across16 nodes."""
import hashlib, json, runpy, subprocess, time
from systems.b271_cached_refinement_gain_gate.data import HERE
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b159_native_refinement_value.workflow import queue, submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(training=[],evaluation=[],phase='training')
    def train_done(task):return (HERE/'training'/['q3','q35'][task]/'TRAINING_COMPLETE.json').exists()
    def eval_done(task):
        family=['q3','q35'][task//8];node=task%8;rows=[r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='calibration'];chosen=[r for i,r in enumerate(rows) if i%64 in range(8*node,8*node+8)];return all((HERE/'calibration'/family/m/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in chosen for m in ['public','trained'])
    while not all(eval_done(t) for t in range(16)):
        for phase,total,done,script in [('training',2,train_done,'train.sbatch'),('evaluation',16,eval_done,'evaluate.sbatch')]:
            active={v[0] for v in queue()};missing=[]
            for task in range(total):
                if done(task) or any(j+'_'+str(task) in active for j in state[phase]):continue
                if phase=='evaluation' and not train_done(task//8):continue
                for job in state[phase]:
                    status=subprocess.check_output(['sacct','-n','-X','-j',job+'_'+str(task),'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(job,task,status)
                missing.append(task)
            if missing and len(active)<20:
                job=submit(str(HERE/'frontier'/script),missing[:20-len(active)])
                if job:state[phase].append(job)
        route_own(state['training']+state['evaluation']);state['phase']='training_and_ready_model_scoring';atomic(path,state);time.sleep(20)
    runpy.run_module('systems.b271_cached_refinement_gain_gate.report',run_name='__main__');state['phase']='development_replay_complete_source_and_actual_cost_and_fresh_check_still_required';atomic(path,state)

if __name__=='__main__':main()
