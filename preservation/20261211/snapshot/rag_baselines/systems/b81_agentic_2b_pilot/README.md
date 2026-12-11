# B81 shared 2B evidence agent pilot

This experiment trains one 2B vision-language model on `<SEARCH>`, `<LOCATE>`,
`<ASK>`, `<GROUND>`, and `<SOLVE>` tasks after frozen retrieval. It preserves the
five-page order from `sft_1000_v2` and keeps all artifacts under the project or
scratch filesystem.

The pilot uses document-separated 300/50/100 train/validation/evaluation
questions. Existing audited visual evidence supplies `<GROUND>` targets;
`sft_1000_v2/manifest.jsonl` supplies document IDs, relevant page positions,
source locators, and verified answers. Qwen3.5-27B supplies the missing trajectory
text, followed by deterministic validation.
