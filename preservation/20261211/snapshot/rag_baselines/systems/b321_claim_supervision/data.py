"""Reuse already verified FIT annotations; no new questions or teacher calls."""
import hashlib,json,re
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b321_claim_supervision';PARENT=ROOT/'experiments/b309_all_expert_source_critic'
def condition_root(name):return HERE/name
def ends(text):
    result={len(text)} if text.strip() else set()
    for m in re.finditer(r'[.!?](?=\s|$)|\n',text):
        end=m.start() if m.group()=='\n' else m.end()
        if text[:end].strip():result.add(end)
    return sorted(result)
def main():
    sm=json.loads((ROOT/'experiments/b296_actual_expert_training/teacher/SOURCE_MAP.json').read_text());summary={};hashes={}
    for f in ['q3','q35','gemma4_e4b']:
        rows=read(PARENT/'data'/(f+'.jsonl'));counts=dict(contexts=len(rows),global_proposals=0,factual_proposals_with_zero_error_targets=0,false_proposals_with_unique_witness=0,unique_error_witnesses=0,ambiguous_or_invalid_witnesses_withheld=0);output=[]
        for r in rows:
            m=sm[f+'::'+r['id']];path=ROOT/'experiments/b300_extractable_source_labels/merged_source'/(m['uid']+'.json');ann=json.loads(path.read_text());hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();labels={c['id']:c for c in ann['teacher']['candidates']};aux={}
            for arm in ['joint','text','refined','fusion']:
                text=r['answers'][arm];spec=[]
                if r['supervision_enabled'][arm]:
                    counts['global_proposals']+=1
                    if r['quality'][arm][1]:
                        spec=[dict(start=0,end=len(text),error=0,all_tokens=True)] if text.strip() else [];counts['factual_proposals_with_zero_error_targets']+=bool(spec)
                    elif m['arms'][arm]:
                        candidate=labels[m['arms'][arm]];assert candidate['label_valid'] and candidate['factually_correct'] is False
                        for e in candidate.get('errors',[]):
                            span=e.get('span','')
                            if isinstance(span,str) and span and text.count(span)==1:spec.append(dict(end=text.index(span)+len(span),error=1,span=span,source_id=e.get('source_id')))
                            else:counts['ambiguous_or_invalid_witnesses_withheld']+=1
                        counts['false_proposals_with_unique_witness']+=bool(spec);counts['unique_error_witnesses']+=len(spec)
                aux[arm]=spec
            output.append(dict(r,claim_supervision=aux))
        summary[f]=counts
        for condition in ['span','matched_control']:
            dest=condition_root(condition);write(dest/'data'/(f+'.jsonl'),output);write(dest/'inputs'/(f+'.jsonl'),read(PARENT/'inputs'/(f+'.jsonl')))
    atomic(HERE/'PROTOCOL.json',dict(version=2,primary_condition='span',control_condition='matched_control',training_questions_and_source_flags_unchanged=True,additional_context_epochs=1,parent_context_epochs=4,rank=8,alpha=16,lora_lr=5e-5,head_lr=1e-3,seed=292,all_language_linear_targets_inherited=True,prefix_and_all_QA_weights_frozen=True,global_loss='Existing mean BCE for three source-quality flags.',auxiliary_loss='Mean factual-error BCE at ends of unique teacher-annotated false spans. Verified-factual candidates provide zero-error targets at all candidate-content tokens, preventing punctuation-only label shortcuts. Ambiguous spans and unknown annotations are withheld, never labeled false.',causal_endpoint_reason='A causal hidden state must see the complete annotated false claim; its earlier tokens can precede the actual error.',matched_control='Same initialized checkpoint, one epoch, context/candidate order, head initialization and global-loss scaling. Where auxiliary labels exist, optimize (global+aux)/2 for span, (global+stop_gradient(aux))/2 for control. Availability masks are unchanged from the retained control, so its gradients are identical despite its different detached auxiliary target positions. Head computation is not claimed exactly equal. Claim head never used online.',inference='Unchanged final hidden-state source readouts and existing policy. No auxiliary head, extra query, teacher or generated rationale online.',no_new_questions_or_teacher_annotations=True,no_CHECK_or_B318_in_weight_fit=True,condition_not_selected_using_test=True,annotation_files_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),summary=summary,inspiration='https://aclanthology.org/2024.acl-long.585/',not_a_claim_of_success=True))
    print(json.dumps(summary))
if __name__=='__main__':main()
