# Multilingual Result Provenance

The selected method is the no-thinking rank-64 QLoRA recipe reproduced by
`workflows/01_train_selected.zsh`. It improved the official multilingual
course evaluation from the Qwen3-1.7B baseline of 51% to 73%.

The controlled local comparison uses deterministic boxed-answer pass@1.
`Global-S` contains one deterministic option permutation per Global-MMLU
example, while `INCLUDE-S` contains three shuffled-option variants per
original example. These shuffled sets test semantic robustness without
treating the small local course validation split as a meaningful selection
metric. MMLU-ProX remains available as an early-development diagnostic, but it
is excluded from the final comparison because improvements on it transferred
poorly.

| approach | Global-MMLU | Global-S | INCLUDE | INCLUDE-S |
| --- | ---: | ---: | ---: | ---: |
| No-thinking QLoRA | 0.479 | 0.493 | 0.559 | 0.541 |
| Interpolated checkpoint | 0.512 | 0.513 | 0.594 | 0.557 |
| Weighted QLoRA | 0.505 | 0.502 | 0.512 | 0.504 |
| BF16 LoRA | 0.478 | 0.464 | 0.571 | 0.516 |

The interpolated checkpoint is strongest on this local suite, while the
selected QLoRA checkpoint has the strongest direct course-evaluation evidence.
The report therefore distinguishes local model-selection results from the
official evaluation result.
