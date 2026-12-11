# Original Gemma reproduction

Phase: **complete**. Full benchmark: **2271/2,271**.

The original 234 fitting examples, saved J/T/R/F answers, teacher labels, 134 calibration questions, BM25@5 policy evidence and measured GPU-stage costs are frozen. No visual-only candidate is added. The checker is trained from scratch with the original seed, batches, epochs and optimizer. Calibration and route-tree rules remain unchanged.

Saved-feature replay passed: **True**. Fresh-training comparison passed: **True**.

Original target: adapted checker features; source threshold 0.0008212703617047674; selected-answer rank at most 0.2010834947108993 selects fusion, otherwise Check-and-Refine. New parameters are compared with the saved artifacts; discrepancies are reported rather than tuned away.

REPLAY_AUDIT.json records deterministic fitting parity. RETRAINING_AUDIT.json compares the freshly trained checker/readouts/tree. Final benchmark answers and timings use fresh execution; source-reference labels are unavailable online.

| Method | Original Avg3 | Reproduced Avg3 |
|---|---:|---:|
| check_refine | 61.1772 | 61.2359 |
| adaptive_refine | 64.6264 | 64.3769 |
