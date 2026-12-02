# Analyst evaluation

`make eval` runs the brief's ten acceptance questions through `POST /ask` and writes:

- `results.md`: pass or fail per question, plus the groundedness score
- `transcripts.json`: every answer, the tool calls behind it, and the grounding check

It needs `LLM_API_KEY` in `.env`. The model is `openai/gpt-oss-120b` on Groq's free tier, at temperature 0.
The script waits 20 s between questions to stay under the free tier's token limit.

## How a question is graded

A question passes only when both of these hold:

1. **Behaviour rule.** A fixed rule in `run_eval.py`, chosen to match the brief's "passes when". For example, Q1 must call `explain` and quote its score, its percentile and each driver's component and value. Q6, Q7 and Q10 must decline. There is no LLM judge, so a failure points at a cause.
2. **Grounding check** (`analyst.grounding`). Every number in the answer must appear in that conversation's tool outputs, after rounding to the answer's own decimals. A number written out in words, such as "eighty-eight point four", counts as a failure. If any number fails, the model gets one chance to fix it. The result is reported either way and is never hidden.

The groundedness score is the share of all numbers across the answers that were traced to a tool.

## What the grounding check accepts

- Numbers from the question itself, such as Q10's "10 Mt" or the coordinates typed in Q1.
- The tool **arguments**. Each tool result carries its request, so an answer may repeat the bbox or the 10 km it asked for.
- AUC, capture and share values written as percentages, for example 0.897 written as 89.7%.
- Signs dropped, for example 20.70 S for −20.70.

**Known limit:** the check compares digits, not meaning. If a small number such as 5 happens to appear in a tool output, an answer can reuse it wrongly, for example "5 drill holes", and still pass. Digits inside IDs and layer codes (`c_59_399`, `D3`) do not count, and a test covers this.

## Run history (single runs, temperature 0)

| Run | Result | What changed after it |
|---|---|---|
| 1 | 6/10 | Q5 and Q8 hit Groq's 429 rate limit, so the gap between questions went from 3 s to 20 s. Q10 refused without saying why, so the prompt now asks for the reason ("the score is a ranking"). Q1's rule needed the driver text word for word, and the model had reworded it while staying correct, so the rule now checks each driver's component and value. |
| 2 | 8/10 | Q3 left out how many deposits were tested, a real miss, so the tool description now asks for it. Q5's correct answer reworded the layer name, so the rule now accepts any recognisable word of it. |
| 3 | 10/10 | Q9 passed but gave a weak reason. `/compare` now returns each component's score points in our model, and the Q9 rule requires the answer to mention weighting. |
| 4 | 10/10 | The grounding check got stricter: numbers now come from JSON values, not digits inside keys and IDs. Q9 had called score points "%", so the field was renamed `our_contribution_points`. |
| 5 | 10/10 | First run through plain `make eval`, which now reads `.env` in Python instead of a shell. Before it, a live answer had said a score "would drop **to** 92.96" when the field meant "by"; the digits were grounded but the meaning was wrong. The field was renamed `score_falls_by_if_absent`. |
| 6 | 10/10 | Re-run after the UI and README work, no analyst changes: 99 of 99 numbers grounded. Q10 still gives no probability, but now explains the cell first and declines in its last sentence ("a relative ranking, not a probability"), where run 5 declined straight away. Both meet the rule; the order of the answer is not fixed at temperature 0. |

Two grading rules were loosened (Q1 and Q5). In both cases the answer was correct and reworded. Each change is described above so a reviewer can judge it.
