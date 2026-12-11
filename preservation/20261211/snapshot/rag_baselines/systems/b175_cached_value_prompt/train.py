"""One epoch on FIT only; CPU Gloo averages only the tiny prompt gradients."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from systems.b175_cached_value_prompt.core import draft_cache, policy_inputs, soft_forward, ab_ids
from systems.b164_cheap_first_native.collect import HERE as CHEAP, SOURCE, ROOT
from systems.b156_native_source_clean_policy.native import read, atomic

HERE = ROOT / 'experiments/b175_cached_value_prompt'
KEYS = ['correct', 'factually_correct', 'complete']


def labels(family):
    cm = json.loads((CHEAP / 'teacher/MAP.json').read_text())
    other = ROOT / 'experiments/b159_native_refinement_value'
    fm = json.loads((other / 'teacher/MAP.json').read_text())
    out = {}
    for path in (CHEAP / 'candidates/fit' / family).glob('*.json'):
        row = json.loads(path.read_text()); qid = row['id']
        a = json.loads((CHEAP / 'teacher/primary' / (cm['fit::' + family + '::' + qid] + '.json')).read_text())['judge']
        b = json.loads((other / 'teacher/primary' / (fm[family + '::' + qid] + '.json')).read_text())['judge']
        out[qid] = dict(target=0 if any(b[k] > a[k] for k in KEYS) else 1,
                        eligible=row['eligible'], answer=row['answer'])
    assert len(out) == 512
    return out


def main():
    from systems.b138_state_aware_cascade.runner import Reader, MODELS
    p = argparse.ArgumentParser(); p.add_argument('--family', required=True); p.add_argument('--model-root', required=True)
    p.add_argument('--smoke', action='store_true'); args = p.parse_args()
    rank = int(os.environ['SLURM_LOCALID']); world = 8
    dist.init_process_group('gloo', init_method='tcp://127.0.0.1:' + os.environ['POLICY_PORT'], rank=rank, world_size=world)
    family = args.family; folder = HERE / ('smoke' if args.smoke else 'training') / family
    folder.mkdir(parents=True, exist_ok=True)
    reader = Reader(family, str(Path(args.model_root) / MODELS[family])); reader.model.requires_grad_(False)
    ids = ab_ids(reader); hidden = reader.model.get_input_embeddings().weight.shape[-1]
    delta = torch.nn.Parameter(torch.zeros((1, 16, hidden), dtype=torch.float32))
    optimizer = torch.optim.AdamW([delta], lr=.01, weight_decay=.01)
    checkpoint = folder / 'policy.pt'; begin = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        delta.data.copy_(saved['delta']); optimizer.load_state_dict(saved['optimizer']); begin = saved['completed_steps']
    known = labels(family)
    rows = sorted(read(SOURCE / 'splits/fit/generation.jsonl'), key=lambda r: hashlib.sha256(('cached-value-175' + r['id']).encode()).hexdigest())
    assert len(rows) == 512
    if not args.smoke:
        # Identical one-epoch exposure; bucket known FIT generation lengths so
        # synchronized ranks do not repeatedly wait for one long draft.
        lengths = {json.loads(p.read_text())['id']: json.loads(p.read_text())['generation']['output_tokens']
                   for p in (CHEAP / 'candidates/fit' / family).glob('*.json')}
        ordered = sorted(rows, key=lambda r: (lengths[r['id']], r['id']))
        batches = [ordered[i:i+world] for i in range(0, len(ordered), world)]
        batches.sort(key=lambda batch: hashlib.sha256(('policy-batch175' + '|'.join(r['id'] for r in batch)).encode()).hexdigest())
        rows = [r for batch in batches for r in batch]
    stop = 2 if args.smoke else 64
    deadline = float(os.environ.get('SLURM_JOB_END_TIME', 'inf'))
    for step in range(begin, stop):
        should_stop = torch.tensor([int(time.time() >= deadline - 150)])
        dist.all_reduce(should_stop, op=dist.ReduceOp.MAX)
        if should_stop.item():
            if rank == 0: atomic(folder / 'STATE.json', dict(phase='checkpointed_needs_resume', completed_steps=step))
            dist.destroy_process_group(); return
        row = rows[step * world + rank]; truth = known[row['id']]
        value, answer, state, prompt = draft_cache(reader, row)
        assert answer == truth['answer'], ('512-token draft parity failed; do not reuse labels', family, row['id'])
        optimizer.zero_grad(set_to_none=True)
        if truth['eligible']:
            inputs = policy_inputs(reader, state, prompt, train=True)
            logits = soft_forward(reader, inputs, delta)
            loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([ids[truth['target']]], device=logits.device))
            loss.backward()
            assert delta.grad is not None and torch.isfinite(delta.grad).all()
            grad = delta.grad.detach().clone(); count = torch.tensor([1.])
            local_loss = float(loss.detach()); local_norm = float(grad.norm())
            del inputs, logits, loss
        else:
            grad = torch.zeros_like(delta); count = torch.tensor([0.]); local_loss = None; local_norm = 0.
        assert all(v.grad is None for v in reader.model.parameters())
        dist.all_reduce(grad); dist.all_reduce(count)
        if count.item():
            delta.grad = grad / count.item(); torch.nn.utils.clip_grad_norm_([delta], 1.); optimizer.step()
        assert torch.isfinite(delta).all()
        atomic(folder / 'steps' / (str(step) + '_' + str(rank) + '.json'), dict(id=row['id'], source_group_id=row['source_group_id'],
            target=truth['target'], eligible=truth['eligible'], parity=True, loss=local_loss, gradient_norm=local_norm,
            base_parameter_gradients=0, delta_norm=float(delta.detach().norm()), no_reference_in_policy_input=True))
        del state
        if rank == 0:
            temp = checkpoint.with_suffix('.tmp')
            torch.save(dict(delta=delta.detach(), optimizer=optimizer.state_dict(), completed_steps=step + 1,
                            family=family, smoke=args.smoke), temp); os.replace(temp, checkpoint)
            print(json.dumps(dict(family=family, step=step + 1, training_steps=stop, delta_norm=float(delta.detach().norm()))), flush=True)
        dist.barrier()
    # This scoring step never loads held-out outcomes or updates parameters.
    evaluation = rows[16:32] if args.smoke else read(SOURCE / 'splits/calibration/generation.jsonl')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    delta.requires_grad_(False)
    for row in evaluation[rank::world]:
        dest = folder / 'scores' / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
        if dest.exists(): continue
        if time.time() >= deadline - 45: break
        value, answer, state, prompt = draft_cache(reader, row)
        prior = CHEAP / 'candidates' / ('fit' if args.smoke else 'calibration') / family / dest.name
        assert answer == json.loads(prior.read_text())['answer'], ('Held-out draft parity failed', family, row['id'])
        # Zero-prompt control gets its own diagnostic cache copy. Its work is
        # not part of the learned policy interval.
        zero = torch.zeros_like(delta)
        zero_inputs = policy_inputs(reader, state, prompt, train=True)
        with torch.inference_mode(): baseline = soft_forward(reader, zero_inputs, zero)
        base_probability = torch.softmax(baseline[ids], dim=-1).cpu().tolist()
        del zero_inputs, baseline
        torch.cuda.synchronize(); start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        tick = time.perf_counter(); start.record()
        inputs = policy_inputs(reader, state, prompt, train=False)
        with torch.inference_mode():
            logits = soft_forward(reader, inputs, delta)
            probability = torch.softmax(logits[ids], dim=-1).cpu().tolist()
            mass = float(torch.softmax(logits, dim=-1)[ids].sum().cpu())
        end.record(); torch.cuda.synchronize()
        atomic(dest, dict(id=row['id'], family=family, source_group_id=row['source_group_id'], answer=answer,
            eligible=bool(answer.strip()), probability_continue=probability[0], AB_mass=mass,
            zero_prompt_probability_continue=base_probability[0], policy_gpu_seconds=start.elapsed_time(end)/1000,
            policy_wall_seconds=time.perf_counter()-tick, generation=value, checkpoint_sha256=digest,
            no_reference_in_policy_input=True, zero_control_diagnostic_cost_excluded=True,
            no_calibration_gradient_updates=True, smoke=args.smoke))
        del inputs, logits, state
    dist.barrier()
    if rank == 0:
        atomic(folder / 'STATE.json', dict(phase='scoring_finished_check_completeness', completed_steps=stop,
            score_records=len(list((folder / 'scores').glob('*.json'))), expected_scores=len(evaluation),
            trainable_parameters=delta.numel(), foundation_weights_frozen=True, confirmation_used=False,
            quality_cost_success_demonstrated=False))
    dist.destroy_process_group()


if __name__ == '__main__': main()
