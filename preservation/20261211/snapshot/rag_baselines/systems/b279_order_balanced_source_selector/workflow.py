"""Interleave small training and read-only evaluation by family."""
import hashlib,json,subprocess,time
from systems.b279_order_balanced_source_selector.data import HERE
from systems.b276_unanchored_cached_choice.run import FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'STATE.json';state=json.loads(path.read_text());state.setdefault('evaluation',[])
    def finished(f):return (HERE/'training'/f/'TRAINING_COMPLETE.json').exists()
    def evaluated(f):return all((HERE/'evaluation'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in read(HERE/'data'/(f+'.jsonl')))
    def bad(j):
        s=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in s for v in ['FAILED','OUT_OF_MEMORY']),(j,s)
    while not all(finished(f) and evaluated(f) for f in FAMILIES):
        active={r[0] for r in queue()};train=[];evaluation=[]
        for i,f in enumerate(FAMILIES):
            if not finished(f) and not any(j+'_'+str(i) in active for j in state['training']):
                for j in state['training']:bad(j+'_'+str(i))
                train.append(i)
            if finished(f) and not evaluated(f) and not any(j+'_'+str(i) in active for j in state['evaluation']):
                for j in state['evaluation']:bad(j+'_'+str(i))
                evaluation.append(i)
        for key,tasks,script in [('training',train,'train.sbatch'),('evaluation',evaluation,'evaluate.sbatch')]:
            if tasks:
                j=submit(str(HERE/'frontier'/script),tasks)
                if j:state[key].append(j)
        state['training_done']={f:finished(f) for f in FAMILIES};route_own(state['training']+state['evaluation']);atomic(path,state);time.sleep(20)
    from systems.b279_order_balanced_source_selector.report import report
    report();state['phase']='source_separated_small_training_check_complete';atomic(path,state)

if __name__=='__main__':main()
