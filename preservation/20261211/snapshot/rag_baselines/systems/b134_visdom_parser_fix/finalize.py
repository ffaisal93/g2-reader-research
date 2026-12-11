"""Publish only after both parser-control arms have all 2,271 judgments."""
import json, fcntl
from systems.b134_visdom_parser_fix.run import ROOT, EXP, SOURCE, atomic
from systems.b126_b116_text_supplement.run import load, metrics
from systems.b131_multifamily_base.run import report
from systems.b133_base_model_summary import main as summary

def main():
    results={}
    for arm in ['final_parse_only','reader_and_final_parse']:
        parent=EXP/'evaluation'/arm
        if len(list((parent/'judgments').glob('*.json')))!=2271:return
        preds=load(parent/'records');judges=load(parent/'judgments','question_id')
        assert len(preds)==len(judges)==2271 and set(preds)==set(judges)
        results[arm]={'scores':metrics(judges.values()),'empty_answers':sum(not v['answer'].strip() for v in preds.values()),'source':str(parent)}
    original=load(SOURCE/'visdom/records');old=load(SOURCE/'visdom/judgments','question_id')
    results['original_failed_format']={'scores':metrics(old.values()),'empty_answers':sum(not v['answer'].strip() for v in original.values())}
    atomic(EXP/'RESULTS.json',{'status':'complete','questions':2271,'arms':results,'primary':'reader_and_final_parse','prompts_and_budgets':'unchanged; cached readers512, fusion1000'})
    with (ROOT/'experiments/RESULT_TABLE_UPDATE.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        atomic(EXP/'READY.json',{'status':'complete','primary':'reader_and_final_parse'})
        report();summary()
    print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
