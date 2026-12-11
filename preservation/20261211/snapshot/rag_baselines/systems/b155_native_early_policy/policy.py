"""Common source-supported early KEEP task; no family identity or future notes."""
SYSTEM = '''Decide whether a document-QA draft can be returned immediately.
You have the question, a visual-reader draft, and raw passages from documents retrieved by the visual search. The passages may be incomplete or have OCR and reading-order errors.
A means return the draft: it fully answers every requested part, is correct, and every important claim is directly supported by the passages with the right entity, condition, number, unit, row, and comparison binding.
B means continue the existing evidence-reading pipeline. Choose B for an error, omission, conflicting evidence, uncertain binding, or insufficient source support. Mere word overlap or a plausible answer is insufficient. Do not infer that an absent statement is false.
Return only A or B.'''

def passages(chunks):
    return '\n\n'.join('Source '+c['chunk_id']+':\n'+c['text'] for c in chunks)

def user(row):
    return ('Question:\n'+row['question']+'\n\nVisual draft:\n'+row['draft']+
            '\n\nRaw passages from visually retrieved documents:\n'+passages(row['policy_chunks']))

SUPPORT_SYSTEM = '''Check whether a draft answer is completely supported by the provided raw source passages for the question. These may contain OCR errors. Do not use outside knowledge or a supplied reference answer. Every requested item and every important draft claim must be directly supported, including the correct entity, condition, number, unit, row, and comparison binding. If passages are insufficient, ambiguous, or conflicting, supported=false. Return JSON only: {"supported":true/false,"citations":[{"chunk_id":"...","quote":"short exact contiguous source quote"}],"reason":"short explanation"}. For supported=true provide at least one exact quote and enough cited source content to substantiate all important claims; word overlap alone is insufficient. Do not quote material absent from the supplied passages.'''

def valid_support(value,chunks):
    by_id={c['chunk_id']:c['text'] for c in chunks}
    refs=value.get('citations',[])
    return (value.get('supported') is True and bool(refs) and
            all(isinstance(v,dict) and v.get('chunk_id') in by_id and
                isinstance(v.get('quote'),str) and bool(v['quote'].strip()) and
                v['quote'] in by_id[v['chunk_id']] for v in refs))
