from collections import Counter
import time
from systems.b348_selected_draft_refinement.common import *


def main(state):
    from systems.b339_complete_model_suite.teacher import primary_key
    from systems.b344_check_refine_candidate_pilot.report import paired_interval
    results={}; complete=True
    lines=['# Refine the higher-ranked draft: controlled diagnostic','', 'Phase: **'+state['phase']+'**','',
        '128 outcome-blind questions per model, balanced across subsets, where the textual draft ranked higher and the frozen checker triggered refinement. Both previous pilot panels are excluded. This conditional panel does not estimate full-benchmark accuracy.', '',
        'Current: saved visual-anchored result. Neutral visual: visual-anchored revision with modality-neutral editor wording. Neutral text: textual-anchored revision with identical neutral wording. All use the same visual evidence note and frozen checker; no new retrieval or checker fitting.', '',
        '| Model | Method | Graded / 128 | Strict | Factual | Complete | Avg3 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for f in BASE_MODELS:
        rows=inputs(f); observed=[]
        for row in rows:
            path=HERE/'full'/f/stem(row)
            if not path.exists(): continue
            r=json.loads(path.read_text())
            bodies=dict(current=r['original_final'], initial_text=r['initial_answers']['text'])
            bodies.update({arm:r['outcomes'][arm]['answer'] for arm in ARMS})
            bodies.update({arm+'_revision':r['outcomes'][arm]['revision'] for arm in ARMS})
            labels={}
            for arm,body in bodies.items():
                p=HERE/'teacher/primary'/(primary_key(row,body)+'.json')
                if p.exists():labels[arm]=[int(json.loads(p.read_text())['judge'][k]) for k in KEYS]
            if len(labels)==len(bodies):observed.append(dict(id=row['id'],dataset=row['dataset'],labels=labels))
        result=dict(n=len(observed),expected=len(rows),methods={});results[f]=result
        if len(observed)!=len(rows):complete=False
        for arm in ['current','initial_text']+ARMS+[a+'_revision' for a in ARMS]:
            values=[o['labels'][arm] for o in observed]
            v=dict(n=len(values));result['methods'][arm]=v
            cells=['']*4
            if len(values)==len(rows):
                percentages=[100*sum(t[i] for t in values)/len(rows) for i in range(3)]
                v.update(percentages=percentages,avg3=sum(percentages)/3)
                cells=[f'{x:.2f}' for x in percentages+[v['avg3']]]
            lines.append('| '+f+' | '+arm+' | '+str(len(values))+' | '+' | '.join(cells)+' |')
        if len(observed)==len(rows):
            for comparator in ['current','neutral_visual','initial_text']:
                changes=[sum(o['labels']['neutral_text'])-sum(o['labels'][comparator]) for o in observed]
                result.setdefault('paired_neutral_text',{})[comparator]=dict(delta_avg3_pp=100*sum(changes)/(3*len(rows)),
                    wins=sum(c>0 for c in changes), losses=sum(c<0 for c in changes), ties=sum(c==0 for c in changes),
                    exploratory_subset_stratified_95ci_pp=paired_interval(observed,changes),
                    strict_wins=sum(o['labels']['neutral_text'][0]>o['labels'][comparator][0] for o in observed),
                    strict_losses=sum(o['labels']['neutral_text'][0]<o['labels'][comparator][0] for o in observed))
            result['neutral_text_selection_counts']=dict(Counter(json.loads((HERE/'full'/f/stem(r)).read_text())['outcomes']['neutral_text']['selected'] for r in rows))
    lines+=['','The JSON contains paired gains, losses and exploratory bootstrap intervals. These intervals treat questions within subsets as sampling units and do not adjust for shared documents or multiple comparisons. No main-table scores or policies are changed. Recorded stages are reused, so this is not a fresh latency measurement.']
    atomic(HERE/'RESULTS.json',dict(models=results,complete=complete,conditional_panel=True,unix=time.time()))
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return complete


def audit():
    from systems.b339_complete_model_suite.teacher import primary_key
    m=json.loads((HERE/'MANIFEST.json').read_text());parity={}
    excluded=set(json.loads((OLD/'PILOT_IDS.json').read_text()))
    for f in BASE_MODELS:
        assert sha(config_path(checker_key(f)))==m['configs'][f]['sha256']
        rows=inputs(f);assert len(rows)==128 and len({r['id'] for r in rows})==128
        assert not {r['id'] for r in rows}&excluded
        passed=set()
        for row in rows:
            req=json.loads((HERE/'generation'/f/('request_'+stem(row))).read_text())
            assert sha(req['source_bank'])==req['source_bank_sha256']
            assert sha(OLD/'replay/full'/f/stem(row))==req['baseline_record_sha256']
            r=json.loads((HERE/'full'/f/stem(row)).read_text())
            assert r['reference_blind'] and r['checker_and_threshold_unchanged'] and r['complete']
            assert r['source_config_sha256']==m['configs'][f]['sha256']
            assert r['id']==row['id'] and r['family']==f
            if r['parity'] is not None:
                assert max(r['parity'].values())<1e-4;passed.add(r['worker'])
            bodies=set(r['initial_answers'].values()) | {r['original_final']}
            for arm in ARMS:
                outcome=r['outcomes'][arm]
                selected,body=chosen(r['initial_answers'],r['scores'],outcome['revision'])
                assert selected==outcome['selected'] and body==outcome['answer']
                bodies.update([body,outcome['revision']])
            for body in bodies:
                labels=json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text())['judge']
                assert all(type(labels[k]) is bool for k in KEYS)
        assert passed==set(range(8)),(f,passed)
        parity[f]=sorted(passed)
    atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,models=2,questions_per_model=128,
        unchanged_checker_parity_workers=parity,outcome_blind_sampling=True,only_edit_changes=True,
        identical_prompt_control=True,final_selection_recomputed=True,conditional_not_population_estimate=True,unix=time.time()))
