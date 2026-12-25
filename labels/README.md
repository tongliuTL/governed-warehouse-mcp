# Label sheets

Each JSONL file is one rater's labels on one blind sheet, and every labelled row names its rater.
The `*_labeled.csv` beside it is the spreadsheet that rater filled in, kept as the record of what
was submitted; `label-import` merged it into the JSONL. Blank sheets (`*.csv` without
`_labeled`) and rubric sheets (`*.rules.csv`) are what the rater was given.

| file | rater | what |
|---|---|---|
| `answer_quality_v3.jsonl` | `model:gpt-6-luna.medium` | 100 trajectories (50 scripted, 50 live), rubric v3 |
| `answer_quality_v4.jsonl` | `model:gpt-6-luna.medium` | the same 100 trajectories, rubric v4 |
| `answer_quality_v4.queue.jsonl` | `model:gemini-neon` | the 20 cells (17 trajectories) where the judge and GPT-6 Luna split under v4; a tie-breaker |

No file here holds human labels yet. Model agreement measures consistency, not correctness, so
these sheets support the committee report, not a claim that the judge is calibrated against
people. Rubric v4 was written after reading the v3 disagreements on these same trajectories, so
v3-to-v4 gains measured here are in-sample.

Reproduce the reports offline:

```bash
uv run gwm-eval calibrate --cassettes cassettes --labels labels/answer_quality_v3.jsonl
uv run gwm-eval calibrate --rubric answer_quality_v4 --cassettes cassettes \
  --labels labels/answer_quality_v4.jsonl --labels labels/answer_quality_v4.queue.jsonl
```
