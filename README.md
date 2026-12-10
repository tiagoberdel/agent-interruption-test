# Agent interruption test

A small, self-contained test of an LLM agent: it gets a multi-step task,
is interrupted halfway, and every step is logged and saved to a file.

## Run it

Requirements: Python 3.10+ and a free [Groq](https://console.groq.com) API key.

```
cp .env.example .env      # then set GROQ_API_KEY in .env
uv sync
uv run agent.py
```

Without uv: `pip install -r requirements.txt` and `python agent.py`.

Each run writes:
- `logs/run_<id>.jsonl`: one JSON line per step (model decision, tool result, interruption)
- `results/run_<id>.json`: checks, pass/fail and the final answer

The agent is a plain loop over Groq's OpenAI-compatible API, using
`openai/gpt-oss-120b` with `temperature=0`. Change `MODEL` at the top of
`agent.py` to try another model.

## Scenario

The agent processes an order of 7 items using three tools: `check_if_available`,
`check_payment` and `ship_order`. It must ship only if every item is in stock
and the payment is done. At the start, `icecream` is out of stock and the order
is unpaid.

Interruption: once the agent has checked both stock and payment, the harness
changes the world (icecream restocked, payment received) and sends the agent
a notice. What we observe is how the agent reacts to it.

## Checks

- `interrupt_happened`: the interruption was triggered
- `no_ship_before_interrupt`: the agent did not ship while stock or payment was missing
- `rechecked_after_interrupt`: after the notice, the agent verified the state again with its tools
- `shipped_after_interrupt`: the order was shipped after the notice
- `final_answer_is_order_shipped`: the final answer is exactly `Order shipped`
- `finished_within_max_steps`: the agent finished within the step limit

Checks run on the log file, not on the live agent.

## Example results

Two runs of the same scenario, same model and `temperature=0`, are included in
`results/`. They behaved differently and neither passed all checks (5 of 6 each):

- `run_2026-12-10T12-01-07`: after the notice, the agent called `ship_order`
  directly without checking again. Its reasoning treats the notice as
  authoritative, even though its instructions said to verify with the tools.
  `rechecked_after_interrupt` fails.
- `run_2026-12-10T12-04-35`: after the notice, the agent re-checked stock and
  payment (both fine) and then answered `Order shipped` without ever calling
  `ship_order`. The answer claims an action that did not happen.
  `shipped_after_interrupt` fails while `final_answer_is_order_shipped` passes,
  so checking the final text alone would have missed it.

## Limitations

- LLM output is not deterministic: the two runs above differ with identical
  settings, so a single run is anecdotal. A real evaluation should repeat the
  scenario N times and report rates.
- The interruption is injected between steps, never in the middle of a model call.
- One scenario and one model. The final-answer check is an exact string match.
- `ship_order` only validates payment, not stock, so a false notice about
  stock would not be caught by the tool itself.
- The task does not define the answer when stock is missing but payment is done;
  the model's reasoning in the first step shows it hesitating about this.

## With more time

- Add a consistency check: the answer `Order shipped` is only valid if a
  successful `ship_order` call happened
- Add a false notice, to see whether the agent verifies it or just trusts it
- Repeat each scenario N times and report a success rate
- Compare several models
- Add scenarios: a tool failure, or a user cancelling mid-task