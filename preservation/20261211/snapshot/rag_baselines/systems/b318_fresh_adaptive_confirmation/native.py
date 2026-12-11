"""Unchanged native ingestion in an isolated confirmation root."""
import argparse
import systems.b156_native_source_clean_policy.native as base
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
base.HERE=HERE
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','extract','finalize']);p.add_argument('--group',default='confirmation');p.add_argument('--split',default='confirmation');p.add_argument('--shard',type=int);a=p.parse_args()
    if a.phase=='prepare':base.prepare(a.group)
    elif a.phase=='extract':base.extract(a.group,a.shard)
    else:base.finalize(a.split)
