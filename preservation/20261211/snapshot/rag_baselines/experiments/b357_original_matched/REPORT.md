# Original-method matched replication: Qwen3.5-4B and Qwen3-VL-32B

Original checker inputs, BM25@5 policy data, prompts, source-label validation/repair, training recipe, readout fitting, CUDA-event cost unit and calibration rules are preserved. See MATCH_AUDIT.json. The 32B model needs vertical memory sharding, with the same eight training replicas and global batch size of 8.

| Model | Critic generation | Policy generation | Training | Benchmark | Status |
|---|---:|---:|---|---:|---|
| Qwen3.5-4B | 432/432 | 368/368 | {'step': 120, 'total_steps': 120, 'epochs': 4} | 2271/2271 | complete |
| Qwen3-VL-32B-Instruct | 432/432 | 368/368 | {'step': 120, 'total_steps': 120, 'epochs': 4} | 0/2271 | complete |
