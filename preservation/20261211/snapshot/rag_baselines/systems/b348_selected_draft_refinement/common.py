import hashlib
import json
from pathlib import Path
from systems.b345_candidate_checker_retraining.common import ROOT, BASE_MODELS, read, atomic, sha, stem, config_path, model_path
from systems.b347_visual_text_confirmation.common import checker_key

HERE = ROOT/'experiments/b348_selected_draft_refinement'
OLD = ROOT/'experiments/b347_visual_text_confirmation'
VARIANT = 'visual_text_pair'
ARMS = ['neutral_visual', 'neutral_text']
KEYS = ['correct', 'factually_correct', 'complete']


def inputs(f):
    return read(HERE/('INPUTS_'+f+'.jsonl'))


def base_record(f, row):
    return json.loads((OLD/'replay/full'/f/stem(row)).read_text())


def editor_prompt(question, draft, ground):
    return 'Original question:\n'+question+'\n\nInitial answer draft:\n'+draft+'\n\nGrounded evidence note:\n'+ground


def chosen(answers, scores, revision):
    from systems.b344_check_refine_candidate_pilot.common import choose_final
    local = dict(visual=answers['visual'], text=answers['text'], revision=revision)
    arm = choose_final(['visual', 'text', 'revision'], local, scores)
    return arm, local[arm]
