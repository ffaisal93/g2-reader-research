"""Durable embedding -> eight-part merge -> smoke -> full -> offline judge."""
import fcntl,json,subprocess,time
from systems.b334_bge7.retrieval import ROOT,HERE


def main():
    with (HERE/'START.lock').open('a') as coordinator:
        fcntl.flock(coordinator,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((HERE/'embeddings'/f'COMPLETE_{i}.json').exists() for i in range(8)):
            job=json.loads((HERE/'EMBED_JOB.json').read_text())['job']
            active=subprocess.check_output(['squeue','-h','-j',job,'-o','%i|%T'],text=True).strip()
            if not active:
                state=dict(phase='embedding_failure_requires_review',job=job)
                (HERE/'START_STATE.json').write_text(json.dumps(state)+'\n')
                raise RuntimeError(str(state))
            (HERE/'START_STATE.json').write_text(json.dumps(dict(phase='embedding',complete_parts=sum((HERE/'embeddings'/f'COMPLETE_{i}.json').exists() for i in range(8))))+'\n')
            time.sleep(10)
        if not (HERE/'BGE_INPUTS.jsonl').exists():
            from systems.b334_bge7.embed import merge
            merge()
        from systems.b334_bge7.workflow import main as workflow
        workflow()


if __name__=='__main__':main()
