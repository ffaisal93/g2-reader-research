"""Post-run explanation and review cases; no model calls or policy updates."""
from collections import Counter
from systems.b348_selected_draft_refinement.common import *
from systems.b339_complete_model_suite.teacher import primary_key


def main():
    assert json.loads((HERE/'FINAL_AUDIT.json').read_text())['complete']
    results=json.loads((HERE/'RESULTS.json').read_text())['models']
    summaries={}; cases=[]
    lines=['# Higher-ranked draft refinement: findings','',
        'The change is not consistently beneficial in this diagnostic. The checkers, thresholds and retrieved evidence were frozen. The 128 questions per model were selected without judge labels from cases where text ranked higher and refinement was triggered; both previous screening panels were excluded.', '',
        '| Model | Current visual-start Avg3 | Visual start, neutral wording | Text start, same neutral wording | Text start minus current (pp) |',
        '|---|---:|---:|---:|---:|']
    for f in BASE_MODELS:
        counts=Counter()
        for row in inputs(f):
            r=json.loads((HERE/'full'/f/stem(row)).read_text())
            def labels(body):
                return [int(json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text())['judge'][k]) for k in KEYS]
            t=labels(r['initial_answers']['text']);v=labels(r['initial_answers']['visual'])
            rv=labels(r['outcomes']['neutral_visual']['revision']);rt=labels(r['outcomes']['neutral_text']['revision'])
            old=labels(r['original_final']);new=labels(r['outcomes']['neutral_text']['answer'])
            counts['visual_initial_correct']+=v[0];counts['text_initial_correct']+=t[0]
            counts['visual_revision_correct']+=rv[0];counts['text_revision_correct']+=rt[0]
            counts['visual_revision_correct_text_revision_wrong']+=bool(rv[0] and not rt[0])
            counts['text_revision_correct_visual_revision_wrong']+=bool(rt[0] and not rv[0])
            counts['current_correct_new_wrong']+=bool(old[0] and not new[0])
            counts['current_wrong_new_correct']+=bool(not old[0] and new[0])
            counts['text_revision_exactly_preserves_text']+=r['outcomes']['neutral_text']['revision']==r['initial_answers']['text']
            if old!=new:
                cases.append(dict(family=f,id=row['id'],dataset=row['dataset'],question=row['question'],
                    initial_drafts=r['initial_answers'],initial_labels=dict(visual=v,text=t),
                    original_final=r['original_final'],original_labels=old,
                    neutral_text=r['outcomes']['neutral_text'],neutral_text_labels=new,
                    revised_answer_labels=dict(visual=rv,text=rt)))
        summaries[f]=dict(counts)
        m=results[f]['methods'];diff=results[f]['paired_neutral_text']['current']
        lines.append(f"| {f} | {m['current']['avg3']:.2f} | {m['neutral_visual']['avg3']:.2f} | {m['neutral_text']['avg3']:.2f} | {diff['delta_avg3_pp']:+.2f} |")
    lines+=['','Qwen3 gains 2.08 points over the current editor (exploratory 95% interval −2.34 to +6.77), largely through completeness; strict correctness increases by one answer. Qwen3.5 loses 3.65 points (−7.03 to −0.52), with nine initially correct final answers lost and one recovered. These are comparisons with the existing visual-start procedure, not whole-benchmark changes.', '',
        'The same-wording comparison also favors the textual start for Qwen3 and the visual start for Qwen3.5. Its exploratory intervals include zero for both models. For Qwen3.5, visual-start revisions are correct on 42/128 questions, versus 37/128 for text-start revisions. A higher ranking for an initial answer therefore does not guarantee a better subsequent revision.', '',
        'The checker was trained on visual-start revisions and remains frozen here. These results evaluate the proposed change with that checker; they do not show that textual-start refinement is intrinsically inferior. No deployed procedure, checker or main-table score was changed.', '',
        'Separately, the previous full 2,271-question V+T replacement has higher observed Avg3 than the original joint+text system: 61.06 versus 59.86 for Qwen3-VL-2B and 63.86 versus 62.73 for Qwen3.5-2B. Those Avg3 intervals include zero and the replacement includes checker retraining. It is an observed gain for these two models rather than an established causal benefit of the candidate change alone.', '',
        'All quality labels are from the same reference-conditioned local judge. Bootstrap intervals are exploratory, do not account for shared-document dependence and are not adjusted for multiple comparisons. The balanced conditional panel is not a full-benchmark accuracy estimate.']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    atomic(HERE/'DIAGNOSTICS.json',dict(models=summaries,no_model_calls=True))
    atomic(HERE/'CHANGED_QUALITY_CASES.json',cases)


if __name__=='__main__':main()
