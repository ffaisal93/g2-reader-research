"""Common source-supported early KEEP task; no family identity or future notes."""
SYSTEM = '''Decide whether a document-QA draft can be returned immediately.
You have the question, a reader draft, and raw retrieved source passages supporting that reader. The draft may come from a visual or textual reader. The passages may be incomplete or have OCR and reading-order errors.
A means return the draft: it fully answers every requested part, is correct, and every important claim is directly supported by the passages with the right entity, condition, number, unit, row, and comparison binding.
B means continue the existing evidence-reading pipeline. Choose B for an error, omission, conflicting evidence, uncertain binding, or insufficient source support. Mere word overlap or a plausible answer is insufficient. Do not infer that an absent statement is false.
Return only A or B.'''

def passages(chunks):
    return '\n\n'.join('Source '+c['chunk_id']+':\n'+c['text'] for c in chunks)

def user(row):
    return ('Question:\n'+row['question']+'\n\nReader draft:\n'+row['draft']+
            '\n\nRaw retrieved source passages:\n'+passages(row['policy_chunks']))

SUPPORT_SYSTEM = '''Check whether a draft answer is completely supported by the provided raw source passages for the question. These may contain OCR errors. Do not use outside knowledge or a supplied reference answer. Every requested item and every important draft claim must be directly supported, including the correct entity, condition, number, unit, row, and comparison binding. If passages are insufficient, ambiguous, or conflicting, supported=false. Return JSON only: {"supported":true/false,"citations":[{"chunk_id":"...","quote":"short exact contiguous source quote"}],"reason":"short explanation"}. For supported=true provide at least one exact quote and enough cited source content to substantiate all important claims; word overlap alone is insufficient. Do not quote material absent from the supplied passages.'''

def valid_support(value,chunks):
    by_id={c['chunk_id']:c['text'] for c in chunks}
    refs=value.get('citations',[])
    return (value.get('supported') is True and bool(refs) and
            all(isinstance(v,dict) and v.get('chunk_id') in by_id and
                isinstance(v.get('quote'),str) and bool(v['quote'].strip()) and
                v['quote'] in by_id[v['chunk_id']] for v in refs))

SOURCE_SPAN_SYSTEM = '''Check whether a draft answer is completely supported by the provided raw source passages for the question. Do not use outside knowledge or a reference answer. Every requested part and every important claim must be supported with the correct entity, condition, number, unit, row and comparison binding. If evidence is insufficient, ambiguous or conflicting, supported=false. Source/line labels are locators, not evidence facts.
Return JSON only: {"supported":true/false,"citations":[{"source_id":"S1","start_line":1,"end_line":4}],"reason":"one short sentence"}.
Select existing source and inclusive line ranges, numbered from 1. Include needed headers and conditions, and every comparison candidate needed to justify a comparison. Select the smallest sufficient ranges. Do not generate or paraphrase quotations; the program will copy the selected text verbatim. For supported=true provide at least one sufficient source range.'''

SPAN_VERIFY_SYSTEM = '''Decide whether the draft fully answers the question and every important claim is directly supported by ONLY these extracted source excerpts. Check all requested items, entities, conditions, numbers, units, row bindings and comparisons. Missing, ambiguous or conflicting support means false. Do not use outside knowledge or a reference answer. Return JSON only: {"supported":true/false,"reason":"one short sentence"}.'''

def source_span_user(row):
    blocks=[]
    for i,c in enumerate(row['policy_chunks'],1):
        lines=['L%d: %s'%(j,line) for j,line in enumerate(c['text'].split('\n'),1)]
        blocks.append('Source S%d (canonical chunk ID %s):\n%s'%(i,c['chunk_id'],'\n'.join(lines)))
    return 'Question:\n'+row['question']+'\n\nReader draft:\n'+row['draft']+'\n\nRaw source passages:\n'+'\n\n'.join(blocks)

def extract_source_spans(value,chunks):
    import re
    refs=value.get('citations',[])
    if value.get('supported') is not True or not isinstance(refs,list) or not refs:return [],False
    extracted=[]
    for ref in refs:
        if not isinstance(ref,dict):return [],False
        sid=str(ref.get('source_id',ref.get('source',''))).strip();match=re.fullmatch(r'(?:source[\s_-]*)?s?([1-9][0-9]*)',sid,re.I)
        if not match:return [],False
        index=int(match.group(1))-1
        if not 0<=index<len(chunks):return [],False
        bounds=[]
        for name,alias in [('start_line','start'),('end_line','end')]:
            n=ref.get(name,ref.get(alias))
            if isinstance(n,str):
                label=re.fullmatch(r'[lL]?([0-9]+)',n.strip())
                if label:n=label.group(1)
            if isinstance(n,bool) or not (isinstance(n,int) or isinstance(n,str) and n.isascii() and n.isdigit()):return [],False
            bounds.append(int(n))
        start,end=bounds;lines=chunks[index]['text'].split('\n')
        if not 1<=start<=end<=len(lines):return [],False
        quote='\n'.join(lines[start-1:end])
        if not quote.strip() or quote not in chunks[index]['text']:return [],False
        extracted.append(dict(source_id='S'+str(index+1),chunk_id=chunks[index]['chunk_id'],start_line=start,end_line=end,quote=quote))
    return extracted,True

def span_verify_user(row,excerpts):
    # The verifier sees original excerpt text, without generated line numbers
    # or numeric source locators that could be mistaken for evidence facts.
    return 'Question:\n'+row['question']+'\n\nReader draft:\n'+row['draft']+'\n\nExtracted source excerpts:\n'+'\n\n--- Source excerpt ---\n'.join(v['quote'] for v in excerpts)
