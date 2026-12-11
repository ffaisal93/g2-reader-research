import hashlib
import json
import uuid
from pathlib import Path

from systems.b339_complete_model_suite.common import MODELS, METHODS, ROOT, model_path, config_path, policy_path, read, sha, stem

HERE = ROOT / 'experiments/b346_matched_warm_timing'
BATCHES = 4


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    tmp.replace(path)


def workers(family):
    return 8 // (2 * MODELS[family]['tp'])


def assigned(family, batch, worker=None):
    rows = read(HERE / 'INPUTS.jsonl')
    count = workers(family)
    indices = range(count) if worker is None else [worker]
    return [r for w in indices for r in rows[batch*count+w::BATCHES*count]]
