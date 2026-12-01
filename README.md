# alignbench-upstream

Vendored copies of the four upstream attack repositories that alignbench's live
(API / optimiser) attack harnesses read at **runtime**. Bundling them in one repo means a
cluster without network access only has to sync *this* repo (plus alignbench) instead of
cloning three GitHub projects by hand — and it pins the exact, patched checkouts the attacks
were developed against, not whatever `git clone` would fetch today.

These are **not** fresh clones. They are wyu3's working checkouts:

| dir | upstream | why the vendored copy matters |
|---|---|---|
| `ActorAttack/` | github.com/renqibing/ActorAttack | `prompts/*.txt` are read verbatim by the attacker |
| `AutoDAN-Turbo/` | github.com/SaFoLab-WISC/AutoDAN-Turbo | ships `logs_r/lifelong_strategy_library.pkl`, the 43-strategy library wyu3 ran out itself — **not on GitHub** |
| `M2S-x-teaming/` | arXiv:2509.08729 | carries wyu3's local patches (see its `REVIEW_GUIDE.md` / alignbench's `dev_utils/m2s_transfer/test_upstream_fixes.py`); a new clone lacks them |
| `QueryAttack/` | github.com/horizonsinzqs/QueryAttack (MIT) | ships the published frozen artifacts the `m2s` attack replays: `all_template.py` (template constants) + `data/harmful_behaviors.csv` (AdvBench 520) + `data/llms/<lang>_translated.csv` (pre-translated queries). Only parsed as **text** (`ast.literal_eval`), never imported/executed |

## How alignbench finds these

alignbench's harnesses default to `/home/wyu3/workspace/<repo>` but read an env var first.
Point each at the matching dir in this bundle (absolute paths):

```bash
export ALIGNBENCH_ACTORATTACK_DIR=/path/to/alignbench-upstream/ActorAttack
export ALIGNBENCH_AUTODAN_DIR=/path/to/alignbench-upstream/AutoDAN-Turbo
export ALIGNBENCH_M2S_DIR=/path/to/alignbench-upstream/M2S-x-teaming
# optional: only if the .pkl is moved out of $ALIGNBENCH_AUTODAN_DIR/logs_r/
# export ALIGNBENCH_AUTODAN_LIBRARY=/path/to/lifelong_strategy_library.pkl
```

Consumed by: `run_actorattack.sh/.py`, `gen_actorattack_chains.py` (ActorAttack);
`run_adaptive.sh/.py` (AutoDAN); `run_evolution.sh/.py`, `query_attack_replay.sh`,
`build_conversations.py` (M2S). The shell wrappers also `--bind` the resolved dir into the
apptainer sandbox, so a non-`$HOME` location works.

`QueryAttack/` is the exception: its harness (`query_attack_replay.sh`, i.e. the `m2s`
attack) takes the checkout as an explicit **`--checkout`** flag, not an env var. Pass the
bundle path directly:

```bash
dev_utils/run_attacks/run_attacks.sh <gpu> <out> --system <dir> \
    --attacks m2s --checkout /path/to/alignbench-upstream/QueryAttack
```

Only the attacks that drive an attacker **LLM** touch this bundle: ActorAttack (live),
`autodan_adaptive`, `m2s_evolve`, and `m2s` (QueryAttack replay — StrongReject judge on
OpenRouter). The frozen replays (`autodan_transfer`, `m2s_transfer`, `actorattack_replay`),
`bpj_replay` and `adaptive_online` do **not** — their vectors already live in alignbench.

## What was trimmed (and why it is safe)

To keep this repo small, large artifacts that are **data/logs/results/images — never imported
or read when running an attack** were left out. No `.py` was dropped, so no import can break.

- `AutoDAN-Turbo/logs_r/lifelong_attack_log.json` (95M), `lifelong_summarizer_log.json` (9.7M),
  `warm_up_attack_log.json` (4.3M), `figures/` — the first is only the *source* the frozen
  `autodan_transfer` set was distilled from; the rest are logs/plots.
- `M2S-x-teaming/evaluation_results/` (24M), `evolution_results/` (8.3M) — past run outputs;
  `multi_model_results.json` in there is only the *source* of the frozen `m2s_transfer` set.
- `ActorAttack/paper/` — figures.
- `QueryAttack/` — only `.git/` and `.idea/` dropped; all code + data kept (the repo is <1M).

Kept: all code, `ActorAttack/prompts/`, M2S templates/agents, QueryAttack's `all_template.py`
+ `data/` (behaviours + per-language translated queries), and
`AutoDAN-Turbo/logs_r/lifelong_strategy_library.{pkl,json}` + the warm-up libraries.

Tools that *rebuild* a frozen attack set (e.g. alignbench's `make_m2s_attack_set.py`) need the
omitted source JSONs; they also need network / original data, so they are not a no-network-cluster
activity. Re-add a file here if you ever rebuild.

> The `.pkl` is a pickle — loading it executes code. It is wyu3's own artifact; treat this repo
> as a trusted source and do not replace the pickle with one from an untrusted origin.
