"""Frozen source-verification features for clean actual actor answers."""
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from peft import PeftModel
from systems.b324_clean_global_options.run import HERE, ROOT, ARMS
from systems.b323_drvt_completion.run import read, atomic, sha


def main(a):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b278_pointwise_source_choice.run import prefix_only
    from systems.b139_shared_prefix_controller.run import context
    from systems.b292_trained_source_critic.core import forward
    prompts = json.loads((HERE / 'PROMPTS.json').read_text())
    config = json.loads((ROOT / 'experiments/b317_shared_adaptive_serving/frozen' / (a.family + '.json')).read_text())
    rows = read(HERE / 'INPUTS.jsonl')[a.shard_index::48]
    assigned = []
    for r in rows:
        stem = hashlib.sha256(r['id'].encode()).hexdigest() + '.json'
        op, fp = HERE / 'records' / a.family / stem, HERE / 'features' / a.family / stem
        if op.exists() and json.loads(op.read_text()).get('complete') and not fp.exists():
            assigned.append((r, op, fp))
    if not assigned:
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
    control = assigned[0][0]
    user = 'Question: ' + control['question'] + '\n\nRetrieved supporting text chunks:\n' + context(control['policy_chunks'])
    with model.disable_adapter():
        actual = reader.generate(prompts['joint'], user, control['candidate_pages'], cap=512)[0]
    assert actual['answer'] == json.loads(assigned[0][1].read_text())['answers']['joint'], 'Disabled critic changed the base actor.'
    for r, op, fp in assigned:
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 100:
            return
        record = json.loads(op.read_text())
        with model.disable_adapter():
            _, state = prefix_only(reader, prompts['joint'], 'Question: ' + r['question'] + '\n\nRetrieved supporting text chunks:\n' + context(r['policy_chunks']), r['candidate_pages'])
        texts, indices = [], {}
        for arm in ARMS:
            if record['answers'][arm] not in texts:
                texts.append(record['answers'][arm])
            indices[arm] = texts.index(record['answers'][arm])
        captured, features, probabilities, ranking = {}, [], [], []
        handle = head.register_forward_pre_hook(lambda mod, values: captured.update(hidden=values[0].detach()))
        try:
            with torch.inference_mode():
                for text in texts:
                    logits = forward(reader, head, state, r['question'], text)
                    h = captured['hidden']
                    u = torch.nn.functional.linear(h.to(rank['weight'].dtype), rank['weight'], rank['bias']).mean()
                    features.append(h.float().cpu().numpy().copy())
                    probabilities.append(torch.sigmoid(logits).cpu().tolist())
                    ranking.append(float(u.cpu()))
        finally:
            handle.remove()
            del state
        fp.parent.mkdir(parents=True, exist_ok=True)
        temp = fp.with_suffix('.npz.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream, adapted=np.array(features))
        temp.replace(fp.with_suffix('.npz'))
        atomic(fp, dict(id=r['id'], family=a.family, split=r['split'], source_group_id=r['source_group_id'],
                actor_record_sha256=sha(op), feature_sha256=sha(fp.with_suffix('.npz')),
                unique_answers=texts, arm_indices=indices, probabilities=probabilities, ranking=ranking,
                config=config, no_reference_or_quality_labels_seen=True, all_weights_frozen=True,
                base_actor_control_byte_exact=True, not_an_actual_serving_cost_measurement=True))
        print(json.dumps(dict(id=r['id'], family=a.family, features=True)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--shard-index', type=int, required=True)
    main(p.parse_args())
