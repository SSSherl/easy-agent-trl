# Verification Matrix

This project uses a three-layer verification stack. Every invariant has an ID,
a TLA+ definition, a runtime assertion, and (where applicable) a property test.
When you change collector/proxy code, check the matrix: does the spec still
describe what the code does?

## Layers

| Layer | Tool | Proves | Location |
|---|---|---|---|
| 1. Design | TLA+ / TLC model checker | the protocol is safe under **every** interleaving | `spec/*.tla` |
| 2. Implementation | hypothesis property tests | the code matches the design on random inputs | `tests/test_properties.py` |
| 3. Runtime | invariant assertions | violations fail loudly in production (fail-fast) | `easyagent/_invariants.py` |

## Collector protocol (`spec/CollectorProtocol.tla`)

Model: 5 adversarial processes (begin / end / attach / finish-ok / finish-open)
against one collector; TLC exhausts the state space (112 states, depth 15,
MAX_TURNS=3, MAX_TOOLS=2). Result: **all invariants verified, no errors**.

| ID | Invariant | TLA+ | Runtime check | Property test |
|---|---|---|---|---|
| INV-01 | turns bounded; +1 per closed turn | `InvTurnsConsistent` | enforced by model (guarded end_turn) | — |
| INV-02 | dangling open turn ⇒ status="error", never silent success | `InvNoSilentSuccess` | `check_inv02_no_silent_success` (in `finish()`) | — |
| INV-03 | at most one open turn | `InvAtMostOneOpenTurn` | enforced by `_open` single slot | — |
| INV-04 | tool results only attach to closed turns, bounded | `InvAttachAfterClose` | `check_inv04_attach_bounds` (in `finish()`) | — |
| INV-05 | finish is terminal | `InvFinishIsTerminal` | `check_inv05_finish_is_terminal` | — |
| INV-06 | success finish leaves no dangling turn | `InvSuccessCleanFinish` | implied by INV-02 runtime check | — |
| — | state respects its type signature | `TypeOK` | pydantic validation on Trajectory | — |

## Proxy rollout lifecycle (`spec/ProxyRollout.tla`)

Model: N concurrent agent processes (verified with 2 and 3 agents), each
owning a rollout; collectors dict + finish/record interleave arbitrarily.
Result: **all invariants verified** (2 agents/2 turns: 49 states;
3 agents/3 turns: 512 states).

| ID | Invariant | TLA+ | Runtime check | Test |
|---|---|---|---|---|
| INV-06 | a rollout finishes at most once | `InvFinishOnce` | `check_inv06_finish_once` (in `ProxyState.finish()`) | `test_finish_twice_raises_invariant` |
| INV-07 | no collector leak (finished ⇒ removed) | `InvNoLeak` | assert in `ProxyState.finish()` | — |
| INV-08 | recorded == served (never record A, serve B) | `InvRecordServeConsistent` | single atomic record+serve step | — |
| INV-09 | turns per rollout bounded | `InvTurnsBounded` | enforced by model | — |
| INV-10 | turns > 0 ⇒ collector open or finished | `InvCollectorAccounted` | `check_inv10_collector_accounted` | `test_inv10_*` |

## Data pipeline properties (`tests/test_properties.py`)

Pure-function guarantees, property-tested on ~1500 random inputs per run:

| ID | Property | Applies to |
|---|---|---|
| PROP-01 | `len(labels) == len(input_ids) == len(attention_mask)` | `to_sft.encode_trajectory` |
| PROP-02 | one assistant message per turn survives flattening | `flatten.flatten_trajectory` |
| PROP-03 | no task entirely dropped (top-1 fallback) | `filter.filter_trajectories` |
| PROP-04 | kept ≥ dropped, per task | `filter.filter_trajectories` |
| PROP-05 | non-None encodings have trainable tokens | `to_sft.encode_trajectory` |
| PROP-06 | envelope extraction stable / never crashes | `answer.extract_response` |
| PROP-07 | JSONL roundtrip is lossless | `storage.save/load_trajectories` |

## How to run

```bash
# Layer 1: TLA+ (needs JDK 17)
java -cp spec/tla2tools.jar pcal.trans spec/CollectorProtocol.tla
java -cp spec/tla2tools.jar tlc2.TLC -config spec/CollectorProtocol.cfg spec/CollectorProtocol.tla
java -cp spec/tla2tools.jar pcal.trans spec/ProxyRollout.tla
java -cp spec/tla2tools.jar tlc2.TLC -config spec/ProxyRollout.cfg spec/ProxyRollout.tla

# Layers 2+3: property tests + runtime assertions
uv run pytest tests/test_properties.py tests/test_invariants.py
```

CI runs all of the above on every push (`.github/workflows/verify.yml`).

## Tooling notes (2026.12 tla2tools build)

- the bounded natural set is `Nat`, not `Naturals` (strict SANY)
- PlusCal `either` is rejected by this build; use one process per choice
- definitions may not forward-reference VARIABLES: invariants live **after**
  the translation block
- `pcal.trans` must run before TLC on a freshly edited `.tla` file
- TLC state dumps go to `spec/states/` (gitignored, can grow to GBs)
