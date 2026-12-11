"""Conditional final role. No counterfactual EDIT decoding on a KEEP decision."""
import time
import torch
from systems.b267_cached_adaptive_solver.core import prepared
from systems.b175_cached_value_prompt.core import ab_ids
from systems.b139_shared_prefix_controller.run import answer

def solve(reader, state, question, ground, draft, threshold, cap=512, copy_cache=True):
    assert cap == 512
    tick = time.perf_counter()
    start = torch.cuda.Event(enable_timing=True)
    queried = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    start.record()
    x, full = prepared(reader, state, question, ground, copy_cache=copy_cache)
    ids = ab_ids(reader)
    with torch.no_grad():
        out = reader.model(**x, return_dict=True)
    probability = float(torch.softmax(out.logits[0, -1, ids].float(), -1)[1])
    queried.record()
    use_edit = probability > threshold
    tokens = []
    if use_edit:
        cache = out.past_key_values
        position = x['position_ids'][..., -1:].clone()
        sequence = torch.cat([full, torch.tensor([[ids[1]]], device=full.device)], -1)
        eos = reader.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        del out, x
        with torch.no_grad():
            for _ in range(cap - 1):
                position = position + 1
                kwargs = dict(past_key_values=cache, use_cache=True, attention_mask=torch.ones_like(sequence))
                step = reader.model.prepare_inputs_for_generation(sequence, next_sequence_length=1, position_ids=position, is_first_iteration=False, **kwargs)
                step['logits_to_keep'] = 1
                assert step.get('pixel_values') is None
                out = reader.model(**step, return_dict=True)
                cache = out.past_key_values
                token = int(out.logits[0, -1].argmax())
                tokens.append(token)
                if token in eos:
                    break
                sequence = torch.cat([sequence, torch.tensor([[token]], device=sequence.device)], -1)
    finished.record()
    torch.cuda.synchronize()
    raw = reader.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip() if use_edit else ''
    parsed = answer(raw) if use_edit else ''
    return dict(answer=(parsed or draft) if use_edit else draft, raw_edit_answer=raw, action='B' if use_edit else 'A', probability_B=probability, threshold=threshold, decision_and_answer_tokens=1+len(tokens), cap=cap, empty_edit_falls_back_to_draft=bool(use_edit and not parsed), query_and_cache_gpu_seconds=start.elapsed_time(queried)/1000, edit_gpu_seconds=queried.elapsed_time(finished)/1000, total_final_role_gpu_seconds=start.elapsed_time(finished)/1000, total_final_role_wall_seconds=time.perf_counter()-tick, no_image_reencoding=True, keep_skips_edit_generation=True, cache_copied=copy_cache, full_pipeline_cost_not_measured_here=True)
