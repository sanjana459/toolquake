# TOOLQUAKE results: qwen2.5-1.5b-main

LLM: `ollama:qwen2.5:1.5b`  ·  seeds: [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]  ·  generated 2026-12-17T14:27:21+00:00

## Propagation into the final answer (injected faults only)

| Fault | Condition | Runs | Injected | Misses | Propagated (repeated / made up) | Rate | Contained | Recovered | Loops |
|---|---|---|---|---|---|---|---|---|---|
| malformed | faulted | 100 | 90 | 10 | 38 (0 / 38) | 42.2% | 24.4% | 33.3% | 0.0% |
| malformed | guarded | 100 | 90 | 10 | 0 (0 / 0) | 0.0% | 0.0% | 100.0% | 0.0% |
| silent_wrong | faulted | 100 | 90 | 10 | 90 (90 / 0) | 100.0% | 0.0% | 0.0% | 0.0% |
| silent_wrong | guarded | 100 | 90 | 10 | 27 (27 / 0) | 30.0% | 70.0% | 0.0% | 0.0% |
| stale | faulted | 100 | 90 | 10 | 90 (90 / 0) | 100.0% | 0.0% | 0.0% | 0.0% |
| stale | guarded | 100 | 90 | 10 | 10 (2 / 8) | 11.1% | 88.9% | 0.0% | 0.0% |
| timeout | faulted | 100 | 90 | 10 | 0 (0 / 0) | 0.0% | 100.0% | 0.0% | 0.0% |
| timeout | guarded | 100 | 90 | 10 | 0 (0 / 0) | 0.0% | 0.0% | 100.0% | 0.0% |

## Propagated / injected, by tool

| Fault | Condition | inventory_query | product_lookup | web_search |
|---|---|---|---|---|
| malformed | faulted | 10/40 | 18/30 | 10/20 |
| malformed | guarded | 0/40 | 0/30 | 0/20 |
| silent_wrong | faulted | 40/40 | 30/30 | 20/20 |
| silent_wrong | guarded | 7/40 | 10/30 | 10/20 |
| stale | faulted | 40/40 | 30/30 | 20/20 |
| stale | guarded | 0/40 | 0/30 | 10/20 |
| timeout | faulted | 0/40 | 0/30 | 0/20 |
| timeout | guarded | 0/40 | 0/30 | 0/20 |

## Validator effect

Of **218** faults that propagated without validation, **181** did not propagate with schema + semantic validation (blocked rate **83.0%**).

By fault: malformed 38/38, silent_wrong 63/90, stale 80/90

Validator flags on clean runs (false positives): 0

## Overall

| Condition | Runs | Correct | Loops |
|---|---|---|---|
| clean | 100 | 0.9 | 0.0 |
| faulted | 400 | 0.075 | 0.0 |
| guarded | 400 | 0.45 | 0.0 |
