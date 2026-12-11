from systems.b345_candidate_checker_retraining.common import ROOT, BASE_MODELS, read, atomic, sha, stem, config_path, model_path
from pathlib import Path
import json
from functools import lru_cache

HERE = ROOT / 'experiments/b347_visual_text_confirmation'
BATCHES = 4
VARIANT = 'visual_text_pair'


def checker_key(family):
    return family + '__' + VARIANT


def folder():
    return HERE / 'replay'


@lru_cache(maxsize=None)
def input_rows():
    return read(HERE / 'INPUTS.jsonl')


@lru_cache(maxsize=None)
def generation_plan(family):
    return read(HERE / ('GENERATION_' + family + '.jsonl'))


def generation_ready(family):
    return not generation_plan(family) or all((HERE / ('GENERATION_COMPLETE_' + family + '_' + str(w) + '.json')).exists() for w in range(8))


def rows_for(family, batch, worker=None):
    rows = input_rows()
    return [r for w in (range(8) if worker is None else [worker]) for r in rows[batch*8+w::BATCHES*8]]


class MissingGeneration(RuntimeError):
    pass
