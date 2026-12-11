"""Reserve one fresh balanced human-reference test before any new answers."""
import hashlib,json,time
from systems.b197_fresh_native_reserve.capacity import HERE,main as capacity,qnorm
from systems.b156_native_source_clean_policy.native import write,atomic

def digest(value):return hashlib.sha256(('fresh-native197-v1'+value).encode()).hexdigest()

def main():
    assert not (HERE/'RESERVATION.json').exists()
    pools,blocked,usedq=capacity();chosen=[];used=set(blocked)
    for stratum in ['figure_or_table','prose']:
        part=[]
        for d in sorted(pools[stratum],key=digest):
            if d in used:continue
            candidates=sorted((r for r in pools[stratum][d] if qnorm(r['question']) not in usedq),key=lambda r:digest(r['question']))
            if not candidates:continue
            r=candidates[0];part.append(r);used.add(d);usedq.add(qnorm(r['question']))
            if len(part)==100:break
        assert len(part)==100,(stratum,len(part));chosen.extend(part)
    gen=[];diag=[]
    for r in sorted(chosen,key=lambda r:digest(r['document_id']+r['question'])):
        uid='ne3_'+digest(r['dataset']+r['source_question_key']+r['question'])[:24]
        gen.append(dict({k:v for k,v in r.items() if k!='reference_answer'},id=uid,source_group_id=r['document_id'],cascade_split='confirmation'))
        diag.append(dict(question_id=uid,question=r['question'],reference_answer=r['reference_answer'],dataset=r['dataset']))
    folder=HERE/'splits/confirmation';write(folder/'source_questions.jsonl',gen);write(folder/'diagnostic.jsonl',diag)
    write(HERE/'source_questions.jsonl',gen);write(HERE/'diagnostic.jsonl',diag)
    assert len({r['document_id'] for r in gen})==200 and not {r['document_id'] for r in gen}&blocked
    atomic(HERE/'RESERVATION.json',dict(created_unix=time.time(),questions=200,papers=200,human_reference_questions=200,
        figure_or_table=100,prose=100,all_old_native_fit_calibration_confirmation_papers_excluded=True,
        known_historical_papers_excluded=True,normalized_historical_questions_excluded=True,foundation_pretraining_overlap_unknown=True,
        source_questions_sha256=hashlib.sha256((folder/'source_questions.jsonl').read_bytes()).hexdigest(),
        no_new_student_answers_generated_or_scored=True,sampling='Fixed salted hash; one question per paper; figures first, then prose from remaining papers.',
        purpose='One fresh confirmation after a single new adaptive procedure is frozen. Corpus/download preparation may proceed before freezing.'))
    print(json.dumps(dict(reserved_questions=200,reserved_papers=200)))

if __name__=='__main__':main()
