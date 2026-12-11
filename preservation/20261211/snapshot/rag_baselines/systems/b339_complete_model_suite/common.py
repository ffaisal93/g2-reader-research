"""One-run, shared-input five-model comparison; keep earlier experiments immutable."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/b339_complete_model_suite'
DEPENDENCY = ROOT / 'experiments/b341_global_model_suite'
METHODS = ['visual_rag', 'text_rag', 'visdom', 'dr_v', 'dr_vt', 'check_refine', 'adaptive_refine']
FIXED = METHODS[:5]
MODELS = {
    'q3': dict(name='Qwen3-VL-2B-Instruct', directory='Qwen-Qwen3-VL-2B-Instruct', base='q3', index=0, old=True, tp=1),
    'q35': dict(name='Qwen3.5-2B', directory='Qwen-Qwen3.5-2B', base='q35', index=1, old=True, tp=1),
    'q35_4b': dict(name='Qwen3.5-4B', directory='Qwen-Qwen3.5-4B', base='q35', index=1, old=False, tp=1),
    'gemma4_e4b': dict(name='Gemma-4-E4B-it', directory='google-gemma-4-E4B-it', base='gemma4_e4b', index=2, old=True, tp=1),
    'q3vl_32b': dict(name='Qwen3-VL-32B-Instruct', directory='Qwen-Qwen3-VL-32B-Instruct', base='q3', index=0, old=False, tp=2),
}
NEW = ['q35_4b', 'q3vl_32b']
KEYS = ['correct', 'factually_correct', 'complete']
ARMS = ['joint', 'text', 'refined', 'fusion', 'visual', 'dr_visual', 'dr_visual_text', 'visual_expert']


def read(path):
    # Unicode line separators can occur inside JSON strings in public source text.
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem(row):
    return hashlib.sha256(row['id'].encode()).hexdigest() + '.json'


def model_path(family):
    return ROOT.parent / 'models' / MODELS[family]['directory']


def config_path(family):
    if MODELS[family]['old']:
        return ROOT / 'experiments/b328_compiled_source_policy/frozen' / (family + '.json')
    return HERE / 'frozen' / (family + '.json')


def policy_path(family):
    if MODELS[family]['old']:
        return ROOT / 'experiments/b328_compiled_source_policy/frozen' / (family + '_policy.json')
    return HERE / 'frozen' / (family + '_policy.json')


def missing_methods(family):
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    return manifest['missing'][family]
