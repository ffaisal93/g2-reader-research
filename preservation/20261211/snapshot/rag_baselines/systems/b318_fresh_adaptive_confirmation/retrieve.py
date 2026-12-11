"""Reuse source-only visual retrieval, no QA generation."""
import systems.b156_native_source_clean_policy.retrieve as base
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
base.HERE=HERE
if __name__=='__main__':base.main()
