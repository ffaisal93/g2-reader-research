"""Prevent teacher style/length artifacts; raw generations remain unchanged."""
import re

def variants(parent,teacher):
 correct=parent['verified_answer'].strip();limit=max(2*len(correct.split()),len(correct.split())+8);out=[];seen=set()
 for raw in teacher['variants']:
  draft=raw['draft'].strip()
  if draft in seen or draft==correct or len(draft.split())>limit:continue
  seen.add(draft);out.append({**raw,'normalization':'deduplicated; at most max(2*corrected_words, corrected_words+8) words'})
 # Binary answers allow a literal, equally short counterfactual without a teacher rationale.
 if correct.lower().rstrip('.!') in ['yes','no','true','false']:
  flip={'yes':'No','no':'Yes','true':'False','false':'True'}[correct.lower().rstrip('.!')]
  if flip not in seen:out.append({'draft':flip,'type':'deterministic_binary_flip','normalization':'Same-length literal binary polarity flip; still requires successful solver replay and primary grading.'})
 return out
