"""Actual two-resident-reader conditional execution, not stage-cost replay.

The fixed development policy is loaded without any question-ID lookup. Cached
answers/scores are consulted only AFTER execution to check reproducibility.
"""
import argparse
import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from peft import PeftModel

from systems.b156_native_source_clean_policy.native import ROOT, read, atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC
from systems.b293_late_source_comparison.run import HERE
from systems.b292_trained_source_critic.core import score
from systems.b276_unanchored_cached_choice.run import capture
from systems.b138_state_aware_cascade.runner import Reader
from systems.b139_shared_prefix_controller.run import context, PROMPTS, BASE_SYSTEM, parse_page_ids, answer
from systems.b183_joint_cheap_control.run import BASE, VISUAL_PRIORITY


class Pair:
    def __init__(self, family, path):
        self.family = family
        self.config = json.loads((HERE/'frozen'/(family+'.json')).read_text())
        for path_key, sha_key, tail in [('adapter', 'adapter_sha256', 'adapter_model.safetensors'),
                                       ('quality_head', 'head_sha256', None)]:
            from pathlib import Path
            p = Path(self.config[path_key]); p = p/tail if tail else p
            assert hashlib.sha256(p.read_bytes()).hexdigest() == self.config[sha_key]
        with torch.cuda.device(0):
            self.root = Reader(family, path)
            self.adapted = PeftModel.from_pretrained(self.root.model, self.config['adapter'], is_trainable=False).eval()
            self.head = torch.nn.Linear(int(self.root.norm.weight.shape[0]), 3, device='cuda', dtype=torch.float32)
            self.head.load_state_dict(torch.load(self.config['quality_head'], map_location='cuda', weights_only=True))
            self.head.eval()
        with torch.cuda.device(1):
            self.other = Reader(family, path)
        self.graphs = []
        if family in ['q3','q35']:
            # Apply the already verified execution optimization to BOTH modes.
            # Cached critic suffixes contain multiple tokens and take the
            # original adapted forward; only ordinary one-token QA decode is
            # replayed. Every executed QA byte still has to match old controls.
            from systems.b249_component_graph_decode.graphs import Manager
            for device, reader in [(0,self.root),(1,self.other)]:
                with torch.cuda.device(device):
                    manager=Manager(reader.model);manager.enable(True);self.graphs.append(manager)
        self.pool = ThreadPoolExecutor(max_workers=2)

    def call(self, device, stage, system, user, pages=None, cap=512):
        with torch.cuda.device(device):
            reader = self.root if device == 0 else self.other
            if device == 0:
                with self.adapted.disable_adapter():
                    v = reader.generate(system, user, pages, cap=cap)[0]
            else:
                v = reader.generate(system, user, pages, cap=cap)[0]
        return dict(v, stage=stage)

    def joint(self, row, snapshot):
        user = 'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
        if not snapshot:
            return self.call(0, 'joint', VISUAL_PRIORITY, user, row['candidate_pages']), None
        with torch.cuda.device(0), self.adapted.disable_adapter():
            v, history, state = capture(self.root, VISUAL_PRIORITY, user, row['candidate_pages'])
            del history
        return dict(v, stage='joint'), state

    def execute(self, row, adaptive):
        tick = time.perf_counter(); trace = []; scores = {}; seen = {}
        tj = self.config['joint_threshold']; tt = self.config['text_threshold']
        if not adaptive:
            jf = self.pool.submit(self.joint, row, False)
            def full_planning():
                # Let SEARCH/LOCATE/GROUND advance while J is still decoding.
                search = self.call(1, 'search', PROMPTS['search'], 'Original question: '+row['question'], None, 160)
                l = self.call(1, 'locate', PROMPTS['locate'], 'Original question: '+row['question']+'\nEvidence request: '+search['answer'], row['candidate_pages'], 192)
                ids = parse_page_ids(l['answer'], [p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
                g = self.call(1, 'ground', PROMPTS['ground'], 'Question: '+row['question'], [p for p in row['candidate_pages'] if p['id'] in ids], 320)
                draft = jf.result()[0]['answer']
                s = self.call(1, 'solve', BASE_SYSTEM, 'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+g['answer'])
                return [search,l,g,s], answer(s['answer']) or draft
            pf = self.pool.submit(full_planning)
            j, _ = jf.result(); planning, final = pf.result(); trace = [j]+planning
            return dict(answer=final,route=2,refinement_executed=True,trace=trace,scores={},
                        wall_seconds=time.perf_counter()-tick,
                        gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),
                        full_planning_overlaps_joint_draft=True)
        # Fixed controls are compiled before launching unnecessary work.
        if adaptive and (tj == 0 or (tj >= 1 and self.config['try_text'] and tt == 0)):
            if tj == 0:
                j, _ = self.joint(row, False); trace.append(j); route = 0
            else:
                j = self.call(1, 'text', BASE, 'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']))
                trace.append(j); route = 1
            return dict(answer=j['answer'], route=route, refinement_executed=False, trace=trace,
                        wall_seconds=time.perf_counter()-tick, gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace), scores={})
        jf = self.pool.submit(self.joint, row, adaptive)
        sf = self.pool.submit(self.call, 1, 'search', PROMPTS['search'], 'Original question: '+row['question'], None, 160)
        j, state = jf.result(); trace.append(j); candidates = {0:j['answer']}
        def judge(k):
            text = candidates[k]
            if text not in seen:
                with torch.cuda.device(0):
                    v = score(self.root, self.head, state, row['question'], text)
                seen[text] = v; trace.append(dict(stage='critic_'+str(k), **v))
            scores[k] = seen[text]['minimum_quality']
            return scores[k]
        route = None
        if adaptive and tj < 1 and judge(0) > tj:
            route = 0
        search = sf.result(); trace.append(search)
        if adaptive and route is None and self.config['try_text'] and tt < 1:
            t = self.call(1, 'text', BASE, 'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']))
            trace.append(t); candidates[1] = t['answer']
            if tt == 0 or judge(1) > tt:
                route = 1
        refined = route is None
        if refined:
            l = self.call(1, 'locate', PROMPTS['locate'], 'Original question: '+row['question']+'\nEvidence request: '+search['answer'], row['candidate_pages'], 192); trace.append(l)
            ids = parse_page_ids(l['answer'], [p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
            g = self.call(1, 'ground', PROMPTS['ground'], 'Question: '+row['question'], [p for p in row['candidate_pages'] if p['id'] in ids], 320); trace.append(g)
            s = self.call(1, 'solve', BASE_SYSTEM, 'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+j['answer']+'\n\nGrounded visual evidence note:\n'+g['answer']); trace.append(s)
            candidates[2] = answer(s['answer']) or j['answer']
            if adaptive:
                if len(set(candidates.values())) > 1:
                    for k in candidates: judge(k)
                    route = max(candidates, key=lambda k:(scores[k], -k))
                else: route = 0
            else: route = 2
        del state
        gpu = sum(v.get('generation_gpu_seconds', v.get('gpu_seconds', 0.)) for v in trace)
        return dict(answer=candidates[route], route=route, refinement_executed=refined, trace=trace,
                    scores=scores, wall_seconds=time.perf_counter()-tick, gpu_seconds=gpu,
                    snapshot_in_joint_cuda_timing=True, background_search_included=True,
                    no_online_teacher=True, no_question_id_in_policy=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--family', required=True); p.add_argument('--model', required=True)
    p.add_argument('--shard-index', type=int, default=0); p.add_argument('--num-shards', type=int, default=4)
    a = p.parse_args()
    split = json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text())
    allrows = [r for r in read(CRITIC/'data'/(a.family+'.jsonl')) if r['id'] in split['check_ids']]
    allrows.sort(key=lambda r:hashlib.sha256(('warm293'+r['id']).encode()).hexdigest())
    assigned=allrows[a.shard_index::a.num_shards]
    if all((HERE/'serving'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in assigned):
        return
    pair = Pair(a.family, a.model)
    # One distinct warmup question per process; warmup results never reported.
    warm = [r for r in read(CRITIC/'data'/(a.family+'.jsonl')) if r['id'] in split['selection_ids']]
    for mode in [False, True]: pair.execute(warm[a.shard_index], mode)
    for index in range(a.shard_index, len(allrows), a.num_shards):
        row = allrows[index]; stem = hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
        dest = HERE/'serving'/a.family/stem
        if dest.exists(): continue
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80: break
        order = ['reference','adaptive'] if index%2 == 0 else ['adaptive','reference']; modes = {}
        for name in order: modes[name] = pair.execute(row, name == 'adaptive')
        # Read previous outputs ONLY after both online executions have finished.
        old = json.loads((ROOT/'experiments/b288_full_reference_controls/records'/a.family/stem).read_text())
        oldscores = json.loads((CRITIC/'evaluation'/a.family/stem).read_text())['scores']
        checks = dict(reference_answer_byte_exact=modes['reference']['answer']==old['answer'])
        reference_stages = {v['stage']:v['answer'] for v in modes['reference']['trace']}
        checks['reference_joint_cached_byte_exact'] = reference_stages['joint']==row['answers']['joint']
        for k in ['search','locate','ground','solve']:
            checks['reference_'+k+'_cached_byte_exact'] = reference_stages[k]==old['stages'][k]['answer']
        for v in modes['adaptive']['trace']:
            k = v['stage']
            if k in reference_stages: checks[k+'_byte_exact'] = v['answer']==reference_stages[k]
            if k.startswith('critic_'):
                role = ['joint','text','refined'][int(k.split('_')[-1])]
                checks[k+'_probability_parity'] = max(abs(x-y) for x,y in zip(v['quality_probabilities'], oldscores[role]['quality_probabilities'])) < 1e-5
            if k == 'text': checks['text_byte_exact'] = v['answer']==row['answers']['text']
        atomic(dest, dict(id=row['id'],family=a.family,order=order,modes=modes,checks=checks,
                         actual_two_resident_replica_execution=True,host=socket.gethostname(),
                         job=os.environ.get('SLURM_JOB_ID'),cold_load_and_warmup_excluded=True,
                         per_question_gpu_stage_seconds_not_energy_or_batch_throughput=True))
        assert all(checks.values()), checks
        print(json.dumps(dict(id=row['id'],checks=checks)),flush=True)
    pair.pool.shutdown()


if __name__ == '__main__': main()
