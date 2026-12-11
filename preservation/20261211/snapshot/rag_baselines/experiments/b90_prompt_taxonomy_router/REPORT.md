# Prompt-role systems with the B88 taxonomy classifier

The taxonomy classifier replaces the B83 guard. It chooses between the direct
unadapted-model answer and the prompt-only modular role answer. No adapters and no
B83 output guard are used. Existing independently judged branch outputs are reused.

| Model | Prompt-role routes | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| qwen3_2b | 222 | 7.20% (109) | 22.16% | 37.45% (567) | 46.10% (698) | 62.09% (940) |
| qwen35_2b | 222 | 5.28% (80) | 19.39% | 40.82% (618) | 50.40% (763) | 58.92% (892) |
