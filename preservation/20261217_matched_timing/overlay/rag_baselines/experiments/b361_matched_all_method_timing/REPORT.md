# Matched nine-method answering-time panel

Same fixed64 questions for every method/model. All nine methods measured fresh on the same workers, with explicit method warmup and randomized method order.
Primary clock: answering after initial evidence retrieval. Initial fixed retrieval, graph loading and graph initial evidence retrieval are outside the clock for all methods; additional retrieval requested by an answering procedure remains inside. These are answer-stage times, not end-to-end RAG times.

| Model | Method | N | Mean s | Median s | P95 s |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | Visual RAG | 64 | 3.125 | 2.826 | 5.447 |
| Qwen3-VL-2B-Instruct | Textual RAG | 64 | 2.674 | 2.801 | 4.953 |
| Qwen3-VL-2B-Instruct | Joint RAG | 64 | 4.498 | 3.075 | 10.648 |
| Qwen3-VL-2B-Instruct | Modality fusion | 64 | 15.187 | 15.436 | 17.130 |
| Qwen3-VL-2B-Instruct | G2-Reader | 64 | 47.641 | 33.425 | 113.394 |
| Qwen3-VL-2B-Instruct | DR-V | 64 | 10.316 | 10.994 | 14.369 |
| Qwen3-VL-2B-Instruct | DR-VT | 64 | 11.508 | 12.343 | 15.026 |
| Qwen3-VL-2B-Instruct | Check-and-Refine | 64 | 12.410 | 14.242 | 24.538 |
| Qwen3-VL-2B-Instruct | Adaptive-Refine | 64 | 10.967 | 7.999 | 24.626 |
| Qwen3.5-2B | Visual RAG | 64 | 4.535 | 4.060 | 7.628 |
| Qwen3.5-2B | Textual RAG | 64 | 4.436 | 4.758 | 7.374 |
| Qwen3.5-2B | Joint RAG | 64 | 6.551 | 5.908 | 14.260 |
| Qwen3.5-2B | Modality fusion | 64 | 38.082 | 38.299 | 45.795 |
| Qwen3.5-2B | G2-Reader | 64 | 263.602 | 230.822 | 685.052 |
| Qwen3.5-2B | DR-V | 64 | 15.522 | 15.796 | 23.121 |
| Qwen3.5-2B | DR-VT | 64 | 18.763 | 17.389 | 30.976 |
| Qwen3.5-2B | Check-and-Refine | 64 | 16.547 | 16.049 | 33.389 |
| Qwen3.5-2B | Adaptive-Refine | 64 | 17.069 | 16.183 | 33.448 |
| Qwen3.5-4B | Visual RAG | 64 | 5.946 | 5.391 | 10.225 |
| Qwen3.5-4B | Textual RAG | 64 | 4.201 | 2.713 | 9.858 |
| Qwen3.5-4B | Joint RAG | 64 | 8.844 | 8.481 | 16.955 |
| Qwen3.5-4B | Modality fusion | 64 | 49.226 | 48.395 | 56.562 |
| Qwen3.5-4B | G2-Reader | 64 | 175.213 | 134.239 | 422.885 |
| Qwen3.5-4B | DR-V | 64 | 18.749 | 18.596 | 27.250 |
| Qwen3.5-4B | DR-VT | 64 | 24.846 | 24.237 | 35.979 |
| Qwen3.5-4B | Check-and-Refine | 64 | 15.216 | 16.152 | 26.707 |
| Qwen3.5-4B | Adaptive-Refine | 64 | 15.312 | 16.990 | 26.710 |
| Gemma-4-E4B-it | Visual RAG | 64 | 3.080 | 2.268 | 9.101 |
| Gemma-4-E4B-it | Textual RAG | 64 | 3.583 | 2.958 | 8.098 |
| Gemma-4-E4B-it | Joint RAG | 64 | 4.594 | 3.874 | 8.763 |
| Gemma-4-E4B-it | Modality fusion | 64 | 40.770 | 40.832 | 51.409 |
| Gemma-4-E4B-it | G2-Reader | 64 | 147.535 | 128.848 | 323.426 |
| Gemma-4-E4B-it | DR-V | 64 | 8.102 | 6.279 | 19.775 |
| Gemma-4-E4B-it | DR-VT | 64 | 9.420 | 7.558 | 20.520 |
| Gemma-4-E4B-it | Check-and-Refine | 64 | 6.991 | 5.580 | 14.289 |
| Gemma-4-E4B-it | Adaptive-Refine | 64 | 32.593 | 40.944 | 62.044 |
| Qwen3-VL-32B-Instruct | Visual RAG | 64 | 10.255 | 10.487 | 15.540 |
| Qwen3-VL-32B-Instruct | Textual RAG | 64 | 8.846 | 8.625 | 15.309 |
| Qwen3-VL-32B-Instruct | Joint RAG | 64 | 15.541 | 13.602 | 28.993 |
| Qwen3-VL-32B-Instruct | Modality fusion | 64 | 52.003 | 51.788 | 59.154 |
| Qwen3-VL-32B-Instruct | G2-Reader | 64 | 131.796 | 100.547 | 324.059 |
| Qwen3-VL-32B-Instruct | DR-V | 64 | 23.431 | 22.755 | 35.271 |
| Qwen3-VL-32B-Instruct | DR-VT | 64 | 27.794 | 27.410 | 44.670 |
| Qwen3-VL-32B-Instruct | Check-and-Refine | 64 | 22.106 | 21.694 | 32.699 |
| Qwen3-VL-32B-Instruct | Adaptive-Refine | 64 | 22.748 | 23.797 | 33.091 |
