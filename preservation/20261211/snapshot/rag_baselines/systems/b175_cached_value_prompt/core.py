"""Train only policy-suffix embeddings; reuse the frozen draft's actual cache.

No source ID, gold reference, or counterfactual answer enters the policy input.
The counterfactual quality difference is an offline training label only.
"""
import copy
import functools
import types
import torch
from systems.b173_cached_policy_grad_smoke.run import tail, GENERATION_ONLY
from systems.b162_answer_boundary_pilot.run import boundary_call
from systems.b160_answer_first_pilot.run import answer_first
from systems.b139_shared_prefix_controller.run import reader_prompt, GENERIC_QA_PROMPT, context, extract_sections


def draft_cache(reader, row):
    prompt = answer_first(reader_prompt(row['question'], GENERIC_QA_PROMPT, 'text', context(row['original_chunks'])))
    original = reader.model.generate
    state = {}

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        state.update(sequence=out.sequences.detach(), cache=out.past_key_values,
                     inputs={k: v for k, v in kwargs.items() if k not in GENERATION_ONLY})
        return out

    reader.model.generate = wrapped
    try:
        value = boundary_call(reader, prompt)
    finally:
        reader.model.generate = original
    assert state['cache'] is not None
    return value, extract_sections(value['answer'])['Answer'], state, prompt


def recurrent_assignment(cache):
    """On a training copy only, avoid overwriting autograd's initial state."""
    def update(self, recurrent_states, layer_idx, state_idx=0, **kwargs):
        layer = self.layers[layer_idx]
        assert layer.is_recurrent_states_initialized[state_idx]
        layer.recurrent_states[state_idx] = recurrent_states
        return recurrent_states
    cache.update_recurrent_state = types.MethodType(update, cache)


def policy_inputs(reader, state, prompt, train=False):
    sequence = state['sequence']
    length = int(state['cache'].get_seq_length())
    assert length == sequence.shape[-1] - 1
    eos = reader.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    if int(sequence[0, -1]) in eos:
        sequence = sequence[:, :-1]
    suffix = tail(reader, '', prompt, None)
    full = torch.cat([sequence, torch.tensor([suffix], device=sequence.device)], dim=-1)
    new_tokens = full.shape[-1] - length
    assert 0 < new_tokens < 256
    cache = copy.deepcopy(state['cache']) if train else state['cache']
    if train and reader.family == 'q35':
        recurrent_assignment(cache)
    original = state['inputs']
    kwargs = {k: v for k, v in original.items()
              if k not in ['input_ids', 'attention_mask', 'position_ids', 'past_key_values']}
    for key in ['token_type_ids', 'mm_token_type_ids']:
        if kwargs.get(key) is not None:
            v = kwargs[key]
            kwargs[key] = torch.cat([v, torch.zeros((*v.shape[:-1], full.shape[-1] - v.shape[-1]),
                                                   device=v.device, dtype=v.dtype)], dim=-1)
    kwargs.update(attention_mask=torch.ones_like(full), past_key_values=cache, use_cache=True)
    positions = reader.model._prepare_position_ids_for_generation(full, dict(kwargs, input_ids=full))
    inputs = reader.model.prepare_inputs_for_generation(full, next_sequence_length=new_tokens,
                position_ids=positions, is_first_iteration=False, **kwargs)
    assert not any(inputs.get(k) is not None for k in ['pixel_values', 'pixel_values_videos']), 'Repeated image input'
    inputs['logits_to_keep'] = 1
    return inputs


def soft_forward(reader, inputs, delta):
    ids = inputs['input_ids']
    embeddings = reader.model.get_input_embeddings()(ids).detach()
    k = delta.shape[1]
    assert embeddings.shape[1] >= k
    scale = embeddings.float().square().mean().sqrt().detach()
    inputs = dict(inputs, input_ids=None, inputs_embeds=torch.cat([
        embeddings[:, :-k], embeddings[:, -k:] + (scale * delta.to(embeddings.device)).to(embeddings.dtype)], dim=1))
    language = reader.model.model.language_model
    if getattr(language, 'hidden_size_per_layer_input', 0):
        inputs['per_layer_inputs'] = language.get_per_layer_inputs(ids, None).detach()
    return reader.model(**inputs, return_dict=True).logits[0, -1].float()


def ab_ids(reader):
    ids = [reader.processor.tokenizer.encode(x, add_special_tokens=False) for x in ['A', 'B']]
    assert all(len(x) == 1 for x in ids)
    return [x[0] for x in ids]
