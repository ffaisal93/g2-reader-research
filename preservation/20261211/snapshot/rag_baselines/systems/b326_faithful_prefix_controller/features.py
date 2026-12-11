"""Exact visual-reader prefix states for a faithful optional-computation test.

Cached answers/labels remain unchanged. Prefill replay is offline collection,
not an online speed claim. Empty parsed visual answers need no critic call.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from peft import PeftModel

from systems.b324_clean_global_options.run import ROOT
from systems.b323_drvt_completion.run import read, atomic, sha

HERE = ROOT / 'experiments/b326_faithful_prefix_controller'
SOURCE = ROOT / 'experiments/b324_clean_global_options'
FAMILIES = ['q3', 'q35', 'gemma4_e4b']


def main(a):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b278_pointwise_source_choice.run import prefix_only
    from systems.b292_trained_source_critic.core import forward
    from systems.b104_visdom_reader.run_visdom import reader_prompt, GENERIC_QA_PROMPT
    from systems.b139_shared_prefix_controller.run import context
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    assert protocol['code_sha256'][str(Path(__file__).relative_to(ROOT))] == sha(Path(__file__))
    config = json.loads((ROOT / 'experiments/b317_shared_adaptive_serving/frozen' / (a.family + '.json')).read_text())
    rows = read(SOURCE / 'INPUTS.jsonl')[a.shard_index::48]
    rows = [r for r in rows if not (HERE / 'features' / a.family / (hashlib.sha256(r['id'].encode()).hexdigest() + '.json')).exists()]
    if not rows:
        return
    assert sha(config['adapter'] + '/adapter_model.safetensors') == config['adapter_sha256']
    assert sha(config['absolute_head']) == config['absolute_sha256'] and sha(config['ranking_head']) == config['ranking_sha256']
    reader = Reader(a.family, a.model)
    model = PeftModel.from_pretrained(reader.model, config['adapter'], is_trainable=False).eval()
    model.requires_grad_(False)
    absolute = torch.load(config['absolute_head'], map_location='cuda', weights_only=True)
    head = torch.nn.Linear(absolute['weight'].shape[1], 3, device='cuda', dtype=absolute['weight'].dtype)
    head.load_state_dict(absolute)
    head.requires_grad_(False)
    rank = torch.load(config['ranking_head'], map_location='cuda', weights_only=True)
    control = rows[0]
    if a.shard_index % 8 == 0:
        stem = hashlib.sha256(control['id'].encode()).hexdigest() + '.json'
        expected = json.loads((SOURCE / 'records' / a.family / stem).read_text())['stages']['fusion_visual']['answer']
        with model.disable_adapter():
            actual = reader.generate('', reader_prompt(control['question'], GENERIC_QA_PROMPT, 'visual'), control['candidate_pages'], cap=512)[0]['answer']
        assert actual == expected, 'Root reader differs from the exact fixed VisDoM prefix.'
        atomic(HERE / 'controls' / (a.family + '_' + str(a.shard_index) + '.json'), dict(
            id=control['id'], byte_exact_visual_reader=True, no_QA_adapter=True,
            expected_sha256=hashlib.sha256(expected.encode()).hexdigest()))
    prompts = json.loads((SOURCE / 'PROMPTS.json').read_text())

    def query(state, question, answer):
        captured = {}
        handle = head.register_forward_pre_hook(lambda mod, values: captured.update(hidden=values[0].detach()))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        tick = time.perf_counter()
        start.record()
        try:
            with torch.inference_mode():
                logits = forward(reader, head, state, question, answer)
                hidden = captured['hidden']
                ranked = torch.nn.functional.linear(hidden.to(rank['weight'].dtype), rank['weight'], rank['bias']).mean()
            end.record()
            torch.cuda.synchronize()
            value = dict(probabilities=torch.sigmoid(logits).cpu().tolist(), ranking=float(ranked.cpu()),
                         gpu_seconds=start.elapsed_time(end) / 1000, wall_seconds=time.perf_counter() - tick)
            return value, hidden.float().cpu().numpy().copy()
        finally:
            handle.remove()

    for row in rows:
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 100:
            return
        stem = hashlib.sha256(row['id'].encode()).hexdigest()
        actor_path = SOURCE / 'records' / a.family / (stem + '.json')
        actor = json.loads(actor_path.read_text())
        answer = actor['answers']['visual_expert']
        out = dict(id=row['id'], family=a.family, split=row['split'], actor_sha256=sha(actor_path),
                   root_answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                   exact_cached_answers_unchanged=True, frozen_config=config,
                   no_reference_or_primary_labels_seen=True,
                   offline_prefill_replay_not_serving_cost=True, empty_visual_answer=not bool(answer.strip()))
        path = HERE / 'features' / a.family / (stem + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        if answer.strip():
            with model.disable_adapter():
                generation, state = prefix_only(reader, '', reader_prompt(row['question'], GENERIC_QA_PROMPT, 'visual'), row['candidate_pages'])
            value, hidden = query(state, row['question'], answer)
            del state
            tmp = path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream, adapted=hidden)
            tmp.replace(path.with_suffix('.npz'))
            out.update(source=value, prefill_replay=generation, feature_sha256=sha(path.with_suffix('.npz')))
        # Cost-only FIT measurement for optional unchanged SCOPE; never a gate input.
        if row['split'] == 'fit':
            with model.disable_adapter():
                generation, state = prefix_only(reader, prompts['joint'], 'Question: ' + row['question'] + '\n\nRetrieved supporting text chunks:\n' + context(row['policy_chunks']), row['candidate_pages'])
            measured = {arm: query(state, row['question'], actor['answers'][arm])[0]
                        for arm in ['joint', 'text', 'refined']}
            del state
            out['scope_fit_cost_only'] = dict(prefill_replay=generation, queries=measured,
                three_queries_charged_conservatively=True, not_online_gate_features=True)
        atomic(path, out)
        print(json.dumps(dict(family=a.family, id=row['id'], features=True)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', required=True, choices=FAMILIES)
    parser.add_argument('--model', required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    main(parser.parse_args())
