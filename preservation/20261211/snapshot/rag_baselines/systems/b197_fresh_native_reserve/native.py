"""Reuse the audited ingestion unchanged, with an isolated fresh-test root."""
import argparse
import systems.b156_native_source_clean_policy.native as base
from systems.b197_fresh_native_reserve.capacity import HERE
base.HERE=HERE
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','extract','finalize','corpus']);p.add_argument('--group',default='confirmation');p.add_argument('--split',default='confirmation');p.add_argument('--shard',type=int);a=p.parse_args()
    if a.phase=='prepare':base.prepare(a.group)
    elif a.phase=='extract':base.extract(a.group,a.shard)
    elif a.phase=='corpus':base.corpus(a.split)
    else:base.finalize(a.split)
