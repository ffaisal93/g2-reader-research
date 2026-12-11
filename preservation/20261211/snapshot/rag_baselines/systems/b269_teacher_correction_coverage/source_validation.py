"""Validate each independent source judgment without masking unrelated answers."""
def candidate_validity(parsed, finish_reason, candidates, source_ids):
    expected={r['id']:r['text'] for r in candidates}
    invalid={key:False for key in expected}
    values=parsed.get('candidates',[]) if isinstance(parsed,dict) else []
    if finish_reason!='stop' or not isinstance(values,list) or not all(isinstance(v,dict) for v in values):return invalid
    if len(values)!=len(expected) or {v.get('id') for v in values}!=set(expected):return invalid
    result={}
    for value in values:
        key=value['id'];valid=all(type(value.get(k)) is bool for k in ['label_valid','correct','factually_correct','complete']) and isinstance(value.get('errors'),list)
        if valid and value['label_valid'] and not value['factually_correct']:
            valid=any(isinstance(e,dict) and isinstance(e.get('span'),str) and e['span'] and e['span'] in expected[key] and e.get('source_id') in source_ids for e in value['errors'])
        result[key]=bool(valid)
    return result
