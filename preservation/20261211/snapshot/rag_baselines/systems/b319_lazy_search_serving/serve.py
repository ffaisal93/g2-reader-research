"""Demand-driven SEARCH: unchanged learned decisions and generated answers.

T consumes the original question and cached chunks, never SEARCH's output.
Therefore J and T can start together. SEARCH is needed only after deferral.
This is a dataflow optimization, not a new policy fitted on confirmation data.
"""
import time
import systems.b317_shared_adaptive_serving.serve as base
from systems.b156_native_source_clean_policy.native import ROOT
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b183_joint_cheap_control.run import BASE
HERE=ROOT/'experiments/b319_lazy_search_serving'
Original=base.Pair
class Pair(Original):
    def execute(self,row,mode):
        if mode!='adaptive':return super().execute(row,mode)
        tick=time.perf_counter();jf=self.pool.submit(self.joint,row,True);tf=self.pool.submit(self.call,1,'text',BASE,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']));j,state=jf.result();text=tf.result();trace=[j,text];candidates={0:j['answer'],1:text['answer']};scores={};seen={};reuse={}
        def judge(k):
            body=candidates[k]
            if body not in seen:seen[body]=self.verify(state,row['question'],body,'critic_'+str(k));trace.append(seen[body])
            else:reuse[str(k)]=next(str(i) for i in scores if candidates[i]==body)
            scores[k]={key:seen[body][key] for key in ['quality_probabilities','minimum_quality','ranking_score']}
        judge(0);judge(1);choice=max([0,1] if text['answer'].strip() else [0],key=lambda k:(scores[k]['ranking_score'],-k));expand=scores[choice]['minimum_quality']<self.config['threshold']
        if expand:
            search=self.call(1,'search',PROMPTS['search'],'Original question: '+row['question'],None,160);trace.append(search);locate=self.call(1,'locate',PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+search['answer'],row['candidate_pages'],192);trace.append(locate);ids=parse_page_ids(locate['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];ground=self.call(1,'ground',PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in ids],320);trace.append(ground);solve=self.call(1,'solve',BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+j['answer']+'\n\nGrounded visual evidence note:\n'+ground['answer']);trace.append(solve);candidates[2]=answer(solve['answer']) or j['answer'];judge(2);available=[k for k in candidates if candidates[k].strip()];choice=max(available,key=lambda k:(scores[k]['ranking_score'],-k)) if available else 0
        del state
        return dict(answer=candidates[choice],route=choice,trace=trace,scores=scores,source_score_exact_duplicate_reuse=reuse,refinement_executed=bool(expand),wall_seconds=time.perf_counter()-tick,gpu_seconds=sum(v.get('generation_gpu_seconds',v.get('gpu_seconds',0.)) for v in trace),source_snapshot_in_joint_timing=True,all_attempted_work_included=True,no_online_teacher=True,no_question_id_in_decision=True,search_executed_only_if_refinement_is_needed=True,text_reader_input_never_uses_search=True,policy_weights_thresholds_and_answer_strings_unchanged=True)
if __name__=='__main__':
    base.HERE=HERE;base.Pair=Pair;base.main()
