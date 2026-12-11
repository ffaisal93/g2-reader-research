"""Read-only adapted and base source states for fitting quality/ranking heads."""
import argparse
import json
import os
import time
from systems.b339_complete_model_suite.common import *


def main(args):
    import numpy as np
    import torch
    from peft import PeftModel
    from systems.b339_complete_model_suite.critic import reader_for, source_state, forward
    rows = read(HERE / 'DEVELOPMENT_INPUTS.jsonl')[args.batch*args.workers+args.worker::args.batches*args.workers]
    reader = reader_for(args.family)
    folder = HERE / 'training' / args.family
    adapted = PeftModel.from_pretrained(reader.model, str(folder / 'adapter'), is_trainable=False).eval()
    adapted.requires_grad_(False)
    head = torch.nn.Linear(int(reader.norm.weight.shape[0]), 3, dtype=torch.float32, device='cuda:0')
    head.load_state_dict(torch.load(folder / 'quality_head.pt', map_location='cuda:0', weights_only=True))
    head.requires_grad_(False).eval()
    for row in rows:
        dest = HERE / 'features' / args.family / stem(row)
        if dest.exists():
            continue
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 150:
            break
        actor = json.loads((HERE / 'dev' / args.family / stem(row)).read_text())
        bodies = list(dict.fromkeys(actor['answers'][arm] for arm in ['joint', 'text', 'refined', 'fusion']))
        indices = {arm: bodies.index(actor['answers'][arm]) for arm in ['joint', 'text', 'refined', 'fusion']}
        state = source_state(reader, adapted, row)
        captured = {}
        handle = head.register_forward_pre_hook(lambda m, x: captured.update(h=x[0].detach().float().cpu().numpy().copy()))
        arrays = {}
        try:
            with torch.inference_mode():
                for feature in ['adapted', 'frozen']:
                    values = []
                    for body in bodies:
                        if feature == 'frozen':
                            with adapted.disable_adapter():
                                forward(reader, head, state, row['question'], body)
                        else:
                            forward(reader, head, state, row['question'], body)
                        values.append(captured['h'])
                    arrays[feature] = np.asarray(values)
                    assert np.isfinite(arrays[feature]).all()
        finally:
            handle.remove()
            del state
        with dest.with_suffix('.tmp.npz').open('wb') as stream:
            np.savez(stream, **arrays)
        dest.with_suffix('.tmp.npz').replace(dest.with_suffix('.npz'))
        atomic(dest, dict(id=row['id'], arm_indices=indices, unique_answers=bodies,
            feature_sha256=sha(dest.with_suffix('.npz')), adapter_sha256=sha(folder / 'adapter/adapter_model.safetensors'),
            no_benchmark_data=True, all_weights_frozen=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--batch', type=int, default=0)
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=8)
    main(p.parse_args())
