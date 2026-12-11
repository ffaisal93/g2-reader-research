"""Model-specific cached-source verification, including a two-GPU 32B checker."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from systems.b339_complete_model_suite.common import *


def reader_for(family):
    import torch
    from systems.b138_state_aware_cascade.runner import Reader
    info = MODELS[family]
    if info['tp'] == 1:
        return Reader(info['base'], str(model_path(family)))
    from transformers import AutoModelForImageTextToText, AutoProcessor
    assert torch.cuda.device_count() >= 2, '32B native verification requires two visible GPUs'
    reader = Reader.__new__(Reader)
    reader.family = info['base']
    torch.set_num_threads(4)
    reader.processor = AutoProcessor.from_pretrained(model_path(family), local_files_only=True)
    reader.model = AutoModelForImageTextToText.from_pretrained(model_path(family),
        local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map='balanced', max_memory={0: '54GiB', 1: '54GiB'}).eval()
    matches = [(n, m) for n, m in reader.model.named_modules() if n.endswith('language_model.norm')]
    assert len(matches) == 1
    reader.norm_name, reader.norm = matches[0]
    reader.events = {}
    assert all(str(d) not in ['cpu', 'disk'] for d in reader.model.hf_device_map.values())
    return reader


def forward(reader, head, state, question, answer, training=False):
    from systems.b277_cached_source_fusion.run import prepared
    from systems.b292_trained_source_critic.data import QUERY
    from systems.b175_cached_value_prompt.core import recurrent_assignment
    x, _ = prepared(reader, state, QUERY.format(question=question, answer=answer))
    if training and reader.family == 'q35':
        recurrent_assignment(x['past_key_values'])
    captured = {}
    handle = reader.norm.register_forward_hook(lambda module, inputs, output: captured.update(hidden=output[0, -1]))
    try:
        out = reader.model(**x, return_dict=True)
    finally:
        handle.remove()
    hidden = captured['hidden'].to(device=head.weight.device, dtype=head.weight.dtype)
    logits = head(hidden)
    del out, x
    return logits


def source_state(reader, adapted, row):
    from systems.b278_pointwise_source_choice.run import prefix_only
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    with adapted.disable_adapter():
        return prefix_only(reader, VISUAL_PRIORITY,
            'Question: ' + row['question'] + '\n\nRetrieved supporting text chunks:\n' + context(row['policy_chunks']),
            row['candidate_pages'])[1]


def make_pair(family, endpoint):
    if MODELS[family]['old']:
        from systems.b330_scope_deployment.collect import make_pair as old_pair
        return old_pair(family, str(model_path(family)), 'split', endpoint)
    import torch
    from peft import PeftModel
    from systems.b329_split_vllm_critic.run import Split
    from systems.b328_compiled_source_policy.serve import Pair as Parent

    class Pair(Split, Parent):
        def verify(self, state, question, text, stage):
            captured = {}
            handle = self.head.register_forward_pre_hook(lambda m, x: captured.update(h=x[0].detach()))
            tick = time.perf_counter()
            try:
                with torch.inference_mode():
                    if self.config['feature'] == 'frozen':
                        with self.adapted.disable_adapter():
                            logits = forward(self.root, self.head, state, question, text)
                    else:
                        logits = forward(self.root, self.head, state, question, text)
                    probabilities = torch.sigmoid(logits).cpu().tolist()
                    h = captured['h']
                    ranking = torch.nn.functional.linear(h.to(self.rank['weight'].dtype), self.rank['weight'], self.rank['bias']).mean()
                    result = dict(stage=stage, quality_probabilities=probabilities,
                        minimum_quality=min(probabilities), ranking_score=float(ranking.cpu()),
                        hidden=h.float().cpu().tolist(), generated_tokens=0,
                        no_new_image_encoding=True, source_cache_copy_and_both_heads_in_timing=True,
                        gpu_seconds=0., gpu_busy_time_unavailable=True)
            finally:
                handle.remove()
            result['wall_seconds'] = time.perf_counter() - tick
            return result

        def execute_policy(self, row):
            from systems.b328_compiled_source_policy.policy import resolve, known_from_retrieval
            tick = time.perf_counter()
            tree = self.policy['tree']
            available = known_from_retrieval(tree, row)
            observed = None
            trace = []
            def ensure():
                nonlocal observed
                if observed is None:
                    observed = self.scope(row)
                    trace.extend(observed['trace'])
                    x = features_from_execution(row, observed, self.config['threshold'])
                    available.update(enumerate(x))
                return observed
            action = resolve(tree, available)
            if action is None:
                ensure()
                action = resolve(tree, available)
            assert action in range(5)
            if action == 0:
                body = ensure()['answer']
            else:
                if action == 1:
                    result = self.visual(row)
                elif action == 2:
                    result = self.fusion(row)
                elif observed is not None and observed['refinement_executed']:
                    result = visual_from_existing_plan(self, row, observed, textual=action == 4)
                else:
                    self.baselines.cache_salt = self.cache_salt + ':route:' + str(action)
                    result = self.baselines.execute(row, 'dr_v' if action == 3 else 'dr_vt')
                trace.extend(result['trace'])
                body = result['answer'] or ensure()['answer']
            return dict(answer=body, trace=trace, action=action,
                scope_executed=observed is not None, wall_seconds=time.perf_counter() - tick,
                no_online_teacher=True, actual_conditional_execution=True, gpu_seconds=0.,
                gpu_busy_time_unavailable=True)

    pair = Pair.__new__(Pair)
    pair.family = family
    pair.endpoint = endpoint
    pair.config = json.loads(config_path(family).read_text())
    pair.policy = json.loads(policy_path(family).read_text()) if policy_path(family).exists() else None
    for key, checksum, tail in [('adapter', 'adapter_sha256', 'adapter_model.safetensors'),
            ('absolute_head', 'absolute_sha256', None), ('ranking_head', 'ranking_sha256', None)]:
        p = Path(pair.config[key])
        assert sha(p / tail if tail else p) == pair.config[checksum]
    pair.root = reader_for(family)
    pair.adapted = PeftModel.from_pretrained(pair.root.model, pair.config['adapter'], is_trainable=False).eval()
    pair.adapted.requires_grad_(False)
    state = torch.load(pair.config['absolute_head'], map_location='cuda:0', weights_only=True)
    pair.head = torch.nn.Linear(state['weight'].shape[1], 3, device='cuda:0', dtype=state['weight'].dtype)
    pair.head.load_state_dict(state)
    pair.head.eval().requires_grad_(False)
    pair.rank = torch.load(pair.config['ranking_head'], map_location='cuda:0', weights_only=True)
    pair.pool = ThreadPoolExecutor(max_workers=2)
    pair.cache_pool = ThreadPoolExecutor(max_workers=1)
    pair.graphs = []
    return pair


def visual_from_existing_plan(pair, row, observed, textual=False):
    """The same question-only Search/Locate/Ground work is already available."""
    from systems.b138_state_aware_cascade.runner import DIRECT
    from systems.b139_shared_prefix_controller.run import context
    from systems.b126_b116_text_supplement.run import BASE_SYSTEM, SOLVER, TEXT_SYSTEM
    from systems.b323_drvt_completion.run import parse_answer
    stages = {value['stage']: value for value in observed['trace']}
    search, ground = stages['search'], stages['ground']
    tick = time.perf_counter()
    direct = pair.call(0, 'direct_visual', DIRECT, 'Question: '+row['question'], row['candidate_pages'], 256)
    user = 'Original question:\n'+row['question']+'\n\nDirect visual answer draft:\n'+direct['answer']+'\n\nGrounded evidence note:\n'+ground['answer']
    trace = [direct]
    if textual:
        chunks = pair.baselines.indexes[row['dataset']].retrieve(search['answer'])
        note = pair.call(0, 'text_ground', TEXT_SYSTEM,
            'Original question:\n'+row['question']+'\n\nEvidence request generated by B82 SEARCH:\n'+search['answer']+'\n\nRetrieved chunks:\n'+context(chunks), None, 512)
        trace.append(note)
        user += '\n\nSupplementary textual evidence (missing requested items only):\n'+note['answer']
    edit = pair.call(0, 'solve', SOLVER if textual else BASE_SYSTEM, user, None, 512)
    trace.append(edit)
    return dict(answer=parse_answer(edit['answer']) or direct['answer'], trace=trace,
        wall_seconds=time.perf_counter()-tick, reused_existing_search_locate_ground=True)


def features_from_execution(row, observed, threshold):
    from systems.b324_clean_global_options.postfit import observed_features
    from systems.b139_shared_prefix_controller.run import answer
    stages = {v['stage']: v for v in observed['trace']}
    bodies = dict(joint=stages['joint']['answer'], text=stages['text']['answer'])
    bodies['refined'] = (answer(stages['solve']['answer']) or bodies['joint']) if 'solve' in stages else ''
    lookup = {}
    for index, arm in enumerate(['joint', 'text', 'refined']):
        if 'critic_' + str(index) in stages:
            lookup[bodies[arm]] = stages['critic_' + str(index)]
    def score(arm):
        value = lookup[bodies[arm]]
        return value['quality_probabilities'], value['ranking_score']
    return observed_features(row, bodies, score, lambda arm: lookup[bodies[arm]]['hidden'], threshold)[2]
