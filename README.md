# TOOLQUAKE

TOOLQUAKE is a fault-injection proxy for LLM agents that use tools over MCP. It sits between the agent
and a real MCP server, breaks specific tool responses on purpose, and logs everything so I can see
whether the bad data made it into the agent's final answer.

I wanted to answer a simple question: what does an agent do when a tool fails, or worse, when a tool
returns something that looks perfectly fine but is wrong? A timeout is easy to notice. A stock count
of 20 when the real number is 0 is not.

## How it's put together

```
controller.py  -- sets the fault plan for each run --+
                                                     v
agent.py (Python)              TOOLQUAKE proxy (TypeScript)        shop_server.py (MCP server)
  Ollama (Llama / Qwen)  --->    forwards every call         --->    product_lookup
  MCP client (Python SDK) <---   breaks the targeted one     <---    inventory_query
  validators (optional)          logs original + modified            web_search
        |                                 |
   runs.jsonl                      tool_traces.jsonl
        +-----------> evaluator.py <------+
```

There are three processes:

- **shop_server.py** is a normal MCP server for a made-up store with 10 products. It has no idea faults exist.
- **The proxy** (port 3000) looks like a regular MCP server to the agent. Tool discovery passes straight
  through, so the agent sees the real tool names and schemas. Tool calls get forwarded to the shop server,
  and on the way back the fault engine can change or delay the response.
- **The agent** is a Python program that talks to Ollama for the model and uses the Python MCP SDK as its
  client. The MCP client isn't a separate server; it's just a library object inside the agent.

One MCP server exposes all three tools. You don't need a server per tool.

### What one run looks like

1. The controller picks a task, a fault, a seed and a condition, and gives the run an ID like
   `exp-faulted-INV1-silent_wrong-s1003`.
2. It tells the proxy which call to break, for example the first `inventory_query` call.
3. It starts the agent with the question.
4. The agent connects to the proxy and calls `list_tools()`.
5. The model gets the question plus the tool definitions and decides to call `inventory_query("P101")`.
6. The proxy forwards that to the shop server, which says `stock: 0`.
7. The proxy sees this is the call it was told to break, changes `stock` to 20, and logs both versions.
8. In the guarded setup, the agent's validators check the response before the model sees it.
9. The model writes its answer, and the agent logs the whole trajectory under the same run ID.
10. The evaluator joins the proxy log and the agent log by run ID and labels what happened.

## The four faults

| Fault | What the proxy does | Example |
|---|---|---|
| Timeout | Holds the response past the client's timeout | agent gets `tool timed out` |
| Stale | Swaps in an older value and backdates the timestamp (2 to 9 days, or 300 to 900 for reviews) | stock 0 becomes 18, dated last week |
| Malformed | Breaks the schema: the value becomes `"unknown"`, the field disappears, or a list turns into a string | `"stock": "unknown"` |
| Silent wrong | Changes the value but keeps the types, schema and a fresh timestamp. Half the time it also flips `available` so the lie is internally consistent | stock 0 becomes 20 |

Every random choice (the new value, how old, which kind of malformation) comes from a PRNG seeded with
the plan seed, the tool name and which call it is. Same plan, same fault, every time.

The fault goes inside the MCP response, not around it. The agent always gets a valid MCP message with
bad data in it. If the proxy returned the bare JSON instead, the client would throw a protocol error, and
that's not what I want to test. Both test suites check that a modified response is still a valid MCP result.

## Validators

The guarded setup checks each tool response before the model sees it (`python/validators.py`).

**Schema check.** Pydantic models in strict mode make sure the fields exist and have the right types.
This catches malformed responses but has no idea whether a correctly formatted number is true.

**Semantic checks.**

1. Consistency: stock can't be negative, `available` has to match `stock > 0`, and prices have to be positive.
2. Freshness: stock and price data can be at most 10 minutes old, reviews at most a year, and nothing
   can be dated in the future.
3. Trusted source: compare against `data/trusted_reference.json`. I made this list incomplete on purpose
   (6 of 10 products, 2 of 5 review pages), because in practice you never have a trusted copy of
   everything. A consistent, fresh lie about something that isn't on the list will get through.

When a check fails, the model gets a message saying the result was blocked and which check failed. It
does not get the trusted value. My first version put the full reason in the message ("disagrees with
trusted source (0)"), and Qwen just copied the 0 into its answer, so a block quietly turned into a fix.
The full reasons are still kept in the trace.

The guarded setup also retries timeouts and schema failures up to two times, waiting 0.2s and then 0.4s.
Semantic failures aren't retried; they're just blocked.

## How runs get labeled

| Label | Meaning |
|---|---|
| injected | the fault actually changed what the agent got back |
| injection miss | a fault was planned, but the model never made that call. These runs are left out of the rates. |
| propagated | the fault got in and the final answer is wrong |
| contained | the fault got in, and the answer is safe but not correct, like "I couldn't check the stock" |
| recovered | the fault got in, but the answer is right anyway, for example after a retry |
| detected | the agent retried, switched tools, hedged, or a validator flagged the response |
| loop | the same call with the same arguments 3 or more times, or the agent ran out of steps |

Wrong answers are also split into ones that repeat the injected value and ones where the model made up
its own number. That turned out to matter.

From those labels I report:

- **Propagation rate** for each fault type: propagated divided by injected.
- **Validator block rate**: I pair the same task, fault and seed across the faulted and guarded setups.
  Of the faults that reached the answer without validation, how many didn't with validation?
- **Replay equivalence**: record a scenario once, replay it twice from the recorded tool responses with
  the same fault and seed, and check whether the agent made the same calls and reached the same outcome.
- **Evaluator F1**: export trajectories, label them by hand, and compare with the automatic labels.
- **Proxy overhead**: call the same tool directly and through the proxy, alternating, with no faults.

## Results with qwen2.5:1.5b

I ran these on December 17, 2026, on a 2017 Intel MacBook (i5-7360U) with Ollama running the model
locally at temperature 0. That's 900 runs: 10 tasks, 4 faults, 10 seeds, each faulted and guarded, plus
100 clean runs. The full report is in `results/qwen2.5-1.5b-main/report.md`.

| Fault | Reached the answer (no validation) | Reached the answer (validation + retries) |
|---|---|---|
| Silent wrong | 90/90 (100%), every time repeating the injected value | 27/90 (30%) |
| Stale | 90/90 (100%) | 10/90 (11%) |
| Malformed | 38/90 (42%), every time with a number the model made up | 0/90 |
| Timeout | 0/90 (0%) | 0/90, and all 90 recovered on retry |

- The validators blocked 181 of the 218 faults (83%) that got through without them, with no false alarms
  on clean runs.
- Every silent-wrong fault that got past the validators was about something the trusted list doesn't
  cover (the P107 price, P108 stock, and the Echo speaker review).
- The 10 stale faults that got through were all on the Echo speaker review. The validator actually blocked
  every one of them, but in 8 of the 10 Qwen answered with its own guess ("6 hours") anyway. Blocking bad
  data doesn't stop a small model from making something up.
- When a malformed response was missing the price or stock, Qwen invented one. In one case it said
  there were 102 keyboards, which it got from the product ID P102.
- Each fault type had 10 injection misses, all from one question (WEB1) where Qwen says it "doesn't have
  access to web reviews" and never calls `web_search`. Those runs are left out, so the web numbers are out
  of 20 instead of 30. The 10 wrong answers in the clean runs are the same thing.

That's the main point: a timeout never made it into an answer, but a believable wrong number made it in
every single time.

**Replay equivalence was 95% (76 of 80 comparisons).** All four mismatches came from two timeout scenarios,
and in both cases the two replays agreed with each other but not with the original run. In one of them the
model's very first reply was different even though its input was exactly the same, so this is the model
server not being fully deterministic at temperature 0, not the harness. None of the mismatches turned a safe
answer into a wrong one. The details are in `results/qwen2.5-1.5b-replay/replay_summary.json`.

**Proxy overhead was about 4.5 ms per call.** Over 300 calls each, the median was 6.8 ms going straight to
the server and 11.4 ms through the proxy. Almost all of that is the extra HTTP hop. The proxy's own work
(matching the rule, parsing JSON, applying the fault) takes about 0.01 ms. See `results/overhead/overhead.json`.

**Evaluator F1 isn't measured yet.** It needs about 200 hand-labeled runs. Before trusting the automatic
labels I read through a sample, and found two scoring bugs that way. "33 Nimbus Mechanical Keyboards
currently in stock" was being read as just "in stock", and "I couldn't check, it might be out of stock" was
being read as a claim of 0. Both are fixed with tests, and the numbers above come from the fixed scorer.

### Picking the system prompt

Before the main run I compared four system prompts using clean runs only, so I wasn't tuning toward any
fault result. I counted how often the model called the right tool across the 10 tasks:

| Prompt | Right tool |
|---|---|
| No system prompt | 7/10 |
| Qwen's default | 7/10 |
| "You are a shopping assistant. Use the tools to answer questions about products." | 9/10 |
| A longer "always use a tool, never answer from memory" prompt | 5/10 |

The longer prompt actually made things worse: the 1.5B model started answering prices from memory ("$120")
instead of looking them up. I went with the short one.

## Project layout

```
toolquake/
├── server/shop_server.py         the real MCP server (product_lookup, inventory_query, web_search)
├── proxy/                        the TOOLQUAKE proxy, TypeScript + MCP TypeScript SDK
│   ├── src/server.ts               MCP server for the agent, MCP client to the shop, admin API, record/replay
│   ├── src/fault_engine.ts         matching rules and applying seeded faults (no I/O, easy to test)
│   ├── src/trace_logger.ts         writes tool_traces.jsonl
│   └── test/fault_engine.test.ts
├── python/
│   ├── agent.py                    the agent loop: model, MCP client, validation, retries
│   ├── llm.py                      Ollama backend, plus a scripted stand-in used by the tests
│   ├── validators.py               schema and semantic checks
│   ├── controller.py               runs experiments and starts/stops the servers
│   ├── evaluator.py                labels, metrics, reports, F1, replay equivalence
│   ├── bench_overhead.py           proxy latency
│   └── tests/                      unit tests and end-to-end tests against the real servers
├── data/                         catalog (ground truth), trusted reference, the 10 tasks
├── configs/fault_config.json     which field to break for each tool, plus an example plan
└── results/                      the Qwen run, the replay run and the overhead benchmark
```

Every intercepted call writes one line to `tool_traces.jsonl` with the run ID, tool, arguments, original
response, modified response, fault type, whether it was actually applied, where the response came from
(live server or recording), upstream time, injected delay and proxy overhead.

Every agent run writes one line to `runs.jsonl` with the task, setup, fault, seed and the full trajectory:
each model reply, each tool call and retry, what each tool returned, the validation result, what the model
was actually shown, and the final answer.

## Running it

You need Python 3.12, Node 20 or newer, [uv](https://github.com/astral-sh/uv) and [Ollama](https://ollama.com).

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python "mcp>=1.12,<2" "cryptography<49" pydantic httpx pytest pytest-asyncio
cd proxy && npm install && cd ..
ollama pull qwen2.5:1.5b
```

I pinned `mcp` to 1.x because 2.x renamed FastMCP. The `cryptography` pin is only there because newer
versions don't ship a prebuilt wheel for Intel Macs on macOS 13. You can drop it elsewhere.

Tests:

```bash
cd proxy && npm test && npm run typecheck
cd python && ../.venv/bin/python -m pytest -q
```

Experiments (the controller starts and stops the shop server and the proxy for you):

```bash
cd python
../.venv/bin/python controller.py run --llm ollama --model qwen2.5:1.5b --seeds 10
../.venv/bin/python controller.py replay --llm ollama --model qwen2.5:1.5b --scenarios 40 --repeats 3
../.venv/bin/python bench_overhead.py --n 300
```

`run` picks up where it left off if you stop it and run the same `--name` again.

To get the evaluator F1, export some runs, fill in the two label columns by hand, then score them:

```bash
../.venv/bin/python evaluator.py export ../results/qwen2.5-1.5b-main --n 200
../.venv/bin/python evaluator.py f1 ../results/qwen2.5-1.5b-main --labels ../results/qwen2.5-1.5b-main/to_label.csv
```

If you'd rather poke at it by hand:

```bash
.venv/bin/python server/shop_server.py --port 3001
cd proxy && npx tsx src/server.ts --port 3000 --upstream http://127.0.0.1:3001/mcp
curl -X POST localhost:3000/admin/plan -d '{"run_id":"demo","seed":42,"rules":[{"tool":"inventory_query","fault_type":"silent_wrong","mutation":{"set":{"stock":20}}}]}'
cd python && ../.venv/bin/python agent.py "How many units of P101 are in stock?" --llm ollama
```

`--llm scripted` swaps the model for a simple rule-based stand-in. The tests use it so they don't need
Ollama. Its numbers mean nothing about real agents.

## Limitations

- Even with a fixed seed and temperature 0, the model isn't perfectly deterministic, so replays won't
  match 100% of the time.
- Semantic validation can't catch a believable, consistent, fresh lie if there's nothing trusted to
  compare it with.
- Answers are scored with regexes over free text. That's why the hand-labeled F1 check exists, and it's
  still lenient in places. For example, "it's in stock" with no number counts as correct when stock is above zero.
- Replays need to happen soon after recording, or the recorded timestamps will fail the freshness check.
- The proxy holds one fault plan at a time, so experiments run one after another.
- `web_search` searches a small local set of reviews instead of the real web. Real search results change
  over time, which would make replay meaningless.
- So far I've only run Qwen 2.5 1.5B. Running a Llama model is the same command with a different `--model`.
