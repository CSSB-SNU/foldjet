# Design models: functional code unification

This file records, per layer, which feature of the design models exists **once** and what each model still supplies.
Sections are written by the agent that owns the layer; this one is the CLI layer.

## CLI layer

Scope: `foldjet design ...` command registration, the option sets every model repeats, start-up helpers, error translation.
Files: `src/foldjet/design/{registry,options,loading,cli,cli_v2}.py` (`registry` and `options` are torch-free: `foldjet design --help`
imports them and must stay light).

### Audit (before)

| feature | where it was copied | what it was |
|---|---|---|
| capability -> model lists | `cli_v2.CAPABILITIES`; help text of `cli.design` / `cli_v2._HELP`; the `Choice` of a skeleton `hallucinate` command in `cli_v2` | hand-kept lists of the same 16 names |
| `--deterministic` default per model | `cli._DETERMINISTIC_BY_DEFAULT` | a dict beside the generators' wiring |
| models wired to `--mpnn` | `cli._MPNN_CONNECTED`, `cli._HANDOFF_MODELS`, `cli._NO_MPNN` (always empty) | three module constants, one dead |
| a model with its own command line behind a verb | `cli._GENERATE_MODELS/_SAMPLE_MODELS/_SCORE_MODELS` filled by three assignments at the end of `cli.py` | model -> command, hand-wired |
| `--seed` | 8 option definitions in `cli.py` (one with help, one without a type), one in `cli_v2.seed_option`, one `click.Option(...)` in `cli_v2._wrapped` | same default / `show_default` / type |
| `--deterministic/--no-deterministic` | 2 definitions (`generate`, `hallucinate`) | same envvar, default, switch |
| `--accept-terms` (+ per-model older spellings) | 3 definitions (`train`, `generate`, `esm3`) | same flag, three aliases |
| `--graph/--no-graph`, `--device`, `--precision`, `--backend`, `--num`, `--out`, `--weights` | 4 + 2 + 1 + 1 + 3 + 6 + 3 definitions | the same click option with other help text |
| error translation | 19 `try: ... except (ImportError, OSError, ValueError[, RuntimeError]) as error: raise click.ClickException(str(error)) from error` | one policy, hand-copied |
| reversed-decorator loops | `_many_options`, `_esmif1_options` | the loop `for option in reversed(...)` twice |
| first-step / card warm-up | `cli._warm_the_card` (decoding-step warm-up) next to `loading.warm_the_card` (context + loaders) | two helpers in two files; `cli` kept its own copy |
| checkpoint page-cache read-ahead | `cli._esmif1` private `_warm_file` thread, identical to `prefetch.prefetch` | a copy of an existing helper |
| dead skeleton | `cli_v2.hallucinate` (67 lines; the group always used `cli.hallucinate`) | dead since the real command exists |

Found but not changed here (other owners, listed for them): `generation/driver.py` (`foldjet-cuda` warm thread),
`hallucination/runner.py` (`foldjet-cuda-warm`), `boltzgen/core.py` / `boltzgen/handoff.py` (import / preload threads) are four more
"create the CUDA context on a thread" copies of `loading.warm_the_card`; `generation.native.NATIVE_MODELS` / `NOT_NATIVE`,
`hallucination.handoff.CONNECTED` and `fused.UPSTREAM_DEFAULTS` are further per-model tables keyed by the same names (they carry data
the registry does not: backends, upstream pipelines); `terms.require("af2" | "genie3" | "esmif1", accepted=...)` passes a constant
`accepted` for terms that need none; `mpnn/settings.MODELS` lists `caliby` (a `sample --model` value, not a `sequence` word).

### The registry

`registry.MODELS` is a tuple of `Model(name, capability, deterministic, mpnn, commands)` rows. Everything below is *derived* from it:

* `registry.capabilities()` -> `cli_v2.CAPABILITIES` (the `generate | hallucinate | sequence` model lists, in row order);
* `registry.deterministic_defaults()` -> `cli._DETERMINISTIC_BY_DEFAULT` (`deterministic=False` rows);
* `registry.mpnn_stage_models()` / `mpnn_handoff_models()` -> `cli._MPNN_CONNECTED` / `cli._HANDOFF_MODELS` (`mpnn="stage" | "handoff"`);
* `registry.dispatch_commands(verb)` -> the tables `_GENERATE_MODELS`, `_SAMPLE_MODELS`, `_SCORE_MODELS` (`commands=(("generate", "esm3_command"),)`
  names the command of that model's own options in `cli.py`; the tables are filled from the rows when `cli.py` has defined its commands).

`options.py` holds the shared options as functions that return the click option: `seed`, `seed_parameter`, `deterministic`, `accept_terms`
(`accept_terms("--accept-apn-terms", help=...)`), `graph`, `device`, `precision`, `backend`, `num`, `out_dir`, `weights_dir`, the combinator
`apply` (first listed = first in `--help`), and `user_errors(*errors)`, the one `ClickException` translation (`RUN_ERRORS` for a run,
`BUILD_ERRORS` for the data builders whose `RuntimeError` is a bug). `loading.warm_first_step(device)` is the decoding-step warm-up;
the ESM-IF1 checkpoint read-ahead is `prefetch.prefetch`.

### Adding a model to the command line

1. A row in `registry.MODELS` (capability; `deterministic=` only if the model has a measured default; `mpnn=` if `--mpnn` reaches it).
2. If it has its own options: a click command in `cli.py` built from `options.*` for the shared ones, wrapped in `with options.user_errors():`,
   and `commands=((verb, "<command attribute>"),)` on the row. No edit to any table.
3. Weights terms: a row in `terms.REGISTRY` and `terms.require(...)` in the model's loader; backend line: `report.say_backends(...)`.

### Gates

Recorded in the report of the unification round (output identity of `generate genie3`, `sample --model caliby` single / many, `generate esm3`
(+ the old `design esm3` spelling), `--help` text of every `design` command, usage / terms error paths, `foldjet design --help` imports no torch).
