"""Reusable prediction and staged sampling; the package root imports this lazily."""
# ruff: noqa: PLC0415, TC001, SLF001 - public runtime hints and private state ownership

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from weakref import WeakSet

import torch

from foldjet.data.inputs.build import Input
from foldjet.errors import InputError, ModelClosedError, TrunkStateError
from foldjet.inputs import Inputs, load_inputs
from foldjet.inputs import normalize_payload as _normalize_payload
from foldjet.inputs import read_inputs as _read_inputs
from foldjet.lifecycle import PROCESS_LOCK, CallGuard
from foldjet.models.architectures.af3 import AlphaFold3
from foldjet.models.config import Config
from foldjet.models.execution import Execution
from foldjet.models.io.options import DEFAULT_SAMPLES as _DEFAULT_SAMPLES
from foldjet.result import DeferredFinish, PredictionResult
from foldjet.stages import TrunkState

if TYPE_CHECKING:
    from collections.abc import Iterator

    from foldjet.models.io.request import Request


#: Structures sampled when neither the caller nor the input asks for a count, in
#: every entry point (``foldjet fold``, ``foldjet fold-batch``, ``foldjet scaling``,
#: :func:`predict`, ``Predictor.__call__`` and :meth:`Predictor.sample_diffusion`,
#: where no count is passed). A YAML spec states its own (``n_diffusion_samples``); a
#: FASTA, a bare command-line sequence and an AF3 JSON input have no such field. This
#: is the documented name; it is defined in `foldjet.models.io.options`, which the
#: parsers read without importing torch.
DEFAULT_SAMPLES = _DEFAULT_SAMPLES


def resolve_config(
    config: Config | Mapping[str, Any] | str | Path | None = None,
) -> Config:
    """Validate a detached configuration from a model, mapping or YAML path."""
    import yaml

    from foldjet.models.config import Config

    if isinstance(config, Config):
        data = config.model_dump()
    elif isinstance(config, (str, Path)):
        data = yaml.safe_load(Path(config).expanduser().read_text()) or {}
    else:
        data = deepcopy(dict(config)) if config is not None else {}
    return Config.model_validate(data)


def _no_templates(model: str, asked: str) -> InputError:
    """Build the error for templates asked of a checkpoint without a template path.

    An unsupported conditioning request raises rather than being dropped
    (MINIWORLD-FORMAT.md): a fold without the templates the input asks for would
    silently be a different fold.
    """
    from foldjet.models import entry, registered_models
    from foldjet.modules.dense.spec import SPECS

    readers = [
        name
        for name in registered_models()
        if SPECS[entry(name).family or "alphafold3"].template_layers
    ]
    message = (
        f"the {model} checkpoint has no template conditioning path, and this input "
        f"asks for templates ({asked}); remove them from the input, or fold it with "
        f"a model that reads templates: {', '.join(readers)}"
    )
    return InputError(message)


def _validate_target(model: str, target: Input) -> None:
    """Validate released-model capabilities without creating prediction artifacts."""
    from foldjet.models import entry
    from foldjet.modules.dense.spec import SPECS

    spec = SPECS[entry(model).family or "alphafold3"]
    if not spec.template_layers and target.spec.template:
        raise _no_templates(model, "`template` / `template_db` in the input YAML")
    if target.spec.save_trajectory:
        message = (
            "Released adapters write final structures only: "
            "remove save_trajectory (default false)"
        )
        raise ValueError(message)
    if target.spec.n_trunk_samples != 1:
        message = "Released adapters currently require n_trunk_samples=1"
        raise ValueError(message)
    if target.spec.diffusion_batch_size != target.spec.n_diffusion_samples:
        message = (
            "Set diffusion_batch_size=n_diffusion_samples; "
            "these adapters do not chunk sampling"
        )
        raise ValueError(message)


@dataclass(frozen=True)
class PredictionPlan:
    """A validated execution request; preparation is separate from persistence."""

    request: Request
    config: Config
    engine_cache_dir: Path | None


@dataclass(frozen=True)
class _ModelOptions:
    name: str
    checkpoint: Path
    config: Config
    cache: Path | None
    device: torch.device | None = None


_CACHE_DIR_WARNED = False


def _warn_engine_cache_dir() -> None:
    """Warn once: the engine has no autotune cache any more, the argument is ignored."""
    global _CACHE_DIR_WARNED  # noqa: PLW0603 - one-time process flag
    if _CACHE_DIR_WARNED:
        return
    _CACHE_DIR_WARNED = True
    message = (
        "engine_cache_dir is deprecated and ignored: foldjet-engine 2.5.0 has no "
        "autotune cache (launch configs come from the engine's pretuned tables)"
    )
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def _model_options(
    model: str,
    config: Any,
    checkpoint: str | Path | None,
    engine_cache_dir: str | Path | None,
) -> _ModelOptions:
    """Validate model policy and checkpoint independently of any target."""
    from foldjet.models import registered_models
    from foldjet.models.checkpoints.lock import check_size
    from foldjet.models.checkpoints.miniworld import resolve_native

    if model not in registered_models():
        message = (
            f"Unsupported model {model!r}; choose from {', '.join(registered_models())}"
        )
        raise ValueError(message)
    resolved = resolve_config(config)
    # resolve_native: <model>.miniworld.pt; a missing file raises with the
    # `foldjet weights convert` command
    weights = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint is not None
        else resolve_native(model)
    )
    if not weights.exists():
        raise FileNotFoundError(weights)
    check_size(weights)
    if engine_cache_dir is not None:
        _warn_engine_cache_dir()
    return _ModelOptions(model, weights, resolved, None)


def _validate_payload_capabilities(model: str, data: dict[str, Any]) -> None:
    """Apply the same template restrictions to raw JSON as resolved YAML inputs."""
    from foldjet.models import entry
    from foldjet.modules.dense.spec import SPECS

    spec = SPECS[entry(model).family or "alphafold3"]
    if not spec.template_layers and any(
        chain.get("protein", {}).get("templates") for chain in data["sequences"]
    ):
        raise _no_templates(model, "`templates` of a protein chain in the input JSON")


def input_seeds(data: Mapping[str, Any] | None) -> list[int]:
    """Return the seeds an AF3 JSON input asks for (``modelSeeds``), validated.

    AlphaFold 3's format requires the field, and ``[0]`` is both what a file that
    cares nothing for seeds carries and the default seed, so a lone zero is read as
    asking for nothing in particular and returned as no seed at all. The values go
    through the same check as ``--seed`` (a non-negative integer below 2**32), which
    ``Config`` would otherwise apply only after the weights were downloaded. A seed
    named twice is one seed: ``[7, 7]`` folds seed 7 once, and ``[0, 0]`` asks for
    nothing, as ``[0]`` does.
    """
    from foldjet.data.inputs.validation import validate_inference_seed

    seeds = (data or {}).get("modelSeeds")
    if seeds is None:
        return []
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
        message = (
            f"modelSeeds must be a list of whole numbers, not {type(seeds).__name__}"
        )
        raise InputError(message)
    checked = []
    for seed in seeds:
        if isinstance(seed, bool):
            message = f"modelSeeds must hold whole numbers, not {seed!r}"
            raise InputError(message)
        try:  # a quoted seed is accepted, as the loader accepts it
            checked.append(validate_inference_seed(seed))
        except (ValueError, TypeError) as error:
            message = f"modelSeeds: {error}"
            raise InputError(message) from error
    once = list(dict.fromkeys(checked))  # a seed named twice is still one seed
    return [] if once == [0] else once


def many_seeds_error(seeds: list[int], *, model: str = "af3") -> InputError:
    """Return the error for an input asking for several seeds: one fold is one seed.

    ``model`` is the model being folded, so the commands quoted fold that one and not
    another; it defaults to the default of `predict`.
    """
    listed = ", ".join(str(seed) for seed in seeds)
    option = ",".join(str(seed) for seed in seeds)  # --seeds takes them without spaces
    message = (
        f"The input's modelSeeds asks for {len(seeds)} seeds ({listed}), and one fold "
        f"runs one seed. Fold them all with `foldjet fold-batch {model} INPUT --out "
        f"DIR --seeds {option}` (in Python: `ff.predict_batch(inputs, out, "
        f'model="{model}", seeds=[{option}])`), or keep one seed in the file and fold '
        "the others one at a time with --seed."
    )
    return InputError(message)


def _seeded_config(
    resolved: Config,
    data: Mapping[str, Any] | None,
    *,
    seed_given: bool,
    model: str = "af3",
) -> Config:
    """Apply the single seed an AF3 JSON input asks for, when no seed was given.

    The input's own ``modelSeeds`` would otherwise be dropped silently: the fold ran
    the default seed 0 whatever the file said. Several seeds raise
    (:func:`many_seeds_error`). A caller that passed a seed of its own keeps it:
    ``seed_given`` says so outright (``Predictor.run_trunk(seed=...)``, which is how a
    batch folds one seed per run), and otherwise a configuration whose seeds are not
    both 0 counts as given -- ``foldjet fold --seed`` resolves into the configuration,
    and its own command checks the two against each other before anything is read
    (:func:`foldjet.models.inference.settle_seed`).
    """
    settled = (resolved.trunk_seed, resolved.diffusion_seed) != (0, 0)
    if seed_given or settled:
        return resolved  # the caller chose; the file's seeds are not read at all
    seeds = input_seeds(data)
    if len(seeds) > 1:
        raise many_seeds_error(seeds, model=model)
    if not seeds:
        return resolved
    return Config.model_validate(
        {**resolved.model_dump(), "trunk_seed": seeds[0], "diffusion_seed": seeds[0]}
    )


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        message = f"{name} must be a positive integer"
        raise InputError(message)
    return value


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Pin the selected CUDA index at load time, independent of later contexts."""
    selected = torch.device("cuda" if device is None else device)
    if selected.type != "cuda":
        message = "FoldJet inference requires a CUDA device"
        raise InputError(message)
    if not torch.cuda.is_available():
        message = "CUDA is unavailable; load_model requires a CUDA runtime"
        built = torch.version.cuda
        if built is not None:
            # The usual cause: a torch built for a newer CUDA than the driver runs
            # (PyPI's default torch is the CUDA 13 build).
            message += (
                f". This torch is built for CUDA {built}; `nvidia-smi` shows "
                "the newest CUDA your driver runs. For CUDA 12.x drivers: "
                "pip install torch==2.13.0+cu129 "
                "--extra-index-url https://download.pytorch.org/whl/cu129"
            )
        raise RuntimeError(message)
    index = torch.cuda.current_device() if selected.index is None else selected.index
    if index >= torch.cuda.device_count():
        message = f"CUDA device index {index} is unavailable"
        raise InputError(message)
    return torch.device("cuda", index)


def _validate_chemistry(
    database: Any, target: Input | None, data: dict[str, Any] | None = None
) -> None:
    """Check referenced chemistry before creating artifacts or loading weights."""
    from foldjet.inputs import check_ccd_codes

    if target is not None:
        for chain in target.chains:
            for code in sorted(set(chain.ccds)):
                if code not in database.lookup:
                    message = (
                        f"Chain {chain.id}: unknown CCD code {code!r}. Check the "
                        "spelling (e.g. ATP, NAG, SEP)."
                    )
                    raise InputError(message)
    elif data is not None:
        check_ccd_codes(database.lookup, data)


def plan_prediction(
    inputs: Inputs | Input | Mapping[str, Any] | str | Path,
    config: Config | Mapping[str, Any] | str | Path | None = None,
    *,
    model: str = "af3",
    checkpoint: str | Path | None = None,
    out: str | Path | None = None,
    samples: int | None = None,
    ccd_db: str | Path | None = None,
    base_dir: str | Path | None = None,
    engine_cache_dir: str | Path | None = None,
    verbose: bool = False,
    seed_given: bool = False,
    _options: _ModelOptions | None = None,
) -> PredictionPlan:
    """Resolve inputs/config/checkpoint before any output directory is created.

    ``seed_given`` says the caller chose the seed itself, so an AF3 JSON input's
    ``modelSeeds`` is not applied over it -- including the seed 0 a configuration
    cannot tell from its default.
    """
    from foldjet.data.ccd import CCDDatabase, default_path
    from foldjet.models.io.paths import output_directory
    from foldjet.models.io.request import Request

    if samples is not None:
        _positive(samples, "samples")
    output = output_directory(out) if out is not None else None
    options = _options or _model_options(model, config, checkpoint, engine_cache_dir)
    resolved, weights, cache = options.config, options.checkpoint, options.cache
    target, data, origin = _read_inputs(
        load_inputs(inputs, base_dir=base_dir), base_dir
    )
    if target is not None:
        if samples is not None:
            target = replace(
                target,
                spec=target.spec.__class__.model_validate(
                    {
                        **target.spec.model_dump(),
                        "n_diffusion_samples": samples,
                        "diffusion_batch_size": samples,
                    }
                ),
            )
        _validate_target(model, target)
        database_path = target.spec.ccd_db
        if (
            ccd_db is not None
            and Path(ccd_db).expanduser().resolve() != database_path.resolve()
        ):
            message = "Spec and selected CCD database disagree"
            raise ValueError(message)
        count = target.spec.n_diffusion_samples
        name = target.spec.name or "prediction"
    else:
        data = _normalize_payload(data)
        _validate_payload_capabilities(model, data)
        resolved = _seeded_config(resolved, data, seed_given=seed_given, model=model)
        database_path = (
            Path(ccd_db).expanduser() if ccd_db is not None else default_path()
        )
        count = samples if samples is not None else DEFAULT_SAMPLES
        name = data["name"]
    if not database_path.exists():
        message = (
            f"CCD database not found: {database_path}. Build it once with "
            "`foldjet ccd download`, or point the input's ccd_db (or FOLDJET_CCD_DB) "
            "at an existing one."
        )
        raise FileNotFoundError(message)
    database = CCDDatabase(database_path)
    _validate_chemistry(database, target, data if target is None else None)
    request = Request.from_config(
        resolved,
        model=model,
        ccd_db=database.root,
        checkpoint=weights,
        input=origin,
        samples=count,
        out=output,
        resolved_input=target,
        target=name,
        input_data=data,
        write_outputs=output is not None,
        verbose=verbose,
        output_policy="path",
        device=str(options.device) if options.device is not None else None,
    )
    return PredictionPlan(request, resolved, cache)


def prepare_prediction(plan: PredictionPlan) -> Request:
    """Prepare MSA rows in memory, or persist the established CLI input artifacts."""
    import json

    from foldjet.data.inputs.build import limit_msa, write_adapter_input

    request = plan.request
    target = request.resolved_input
    output = request.out
    if request.write_outputs and output is None:
        message = "An output run directory is required"
        raise ValueError(message)
    if target is not None:
        target = limit_msa(
            target,
            request.msa_depth,
            output / "prepared-msa" if output is not None else None,
        )
        request = replace(request, resolved_input=target)
    if not request.write_outputs or output is None:
        return request
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.config.json").write_text(
        plan.config.model_dump_json(indent=2) + "\n"
    )
    if target is not None:
        artifacts = {
            "msa-species-aliases.json": target.msa_species,
            "input.resources.json": target.resources(),
            "input.spec.json": target.spec.model_dump(mode="json"),
            "chain-map.json": [
                {"index": c.index, "id": c.id, "letter": c.letter}
                for c in target.chains
            ],
        }
        for name, value in artifacts.items():
            (output / name).write_text(json.dumps(value, indent=2) + "\n")
        path = output / "input.adapter.json"
        write_adapter_input(target, path, request.trunk_seed)
        request = replace(request, input=path)
    elif request.input_data is not None:
        path = output / "input.adapter.json"
        data = {**request.input_data, "modelSeeds": [request.trunk_seed]}
        path.write_text(json.dumps(data, indent=2) + "\n")
        request = replace(request, input=path)
    return request


class Predictor:
    """A model owning its CUDA device, execution wrappers and retained trunk states."""

    def __init__(
        self,
        options: _ModelOptions,
        network: AlphaFold3,
        execution: Execution,
    ) -> None:
        self._options = options
        self._network: Any = network
        self._execution: Any = execution
        self._language_models: dict[str, Any] = {}
        self._guard = CallGuard()
        self._token = object()
        self._states: WeakSet[TrunkState] = WeakSet()

    def __repr__(self) -> str:
        return (
            f"Predictor(model={self.name!r}, device={str(self.device)!r}, "
            f"closed={self.closed})"
        )

    @property
    def name(self) -> str:
        """Registered model name."""
        return self._options.name

    @property
    def device(self) -> torch.device:
        """The CUDA device fixed when this model was loaded."""
        if self._options.device is None:
            message = "This predictor has no configured device"
            raise RuntimeError(message)
        return self._options.device

    @property
    def closed(self) -> bool:
        """Whether weights and active trunk states have been released."""
        return self._network is None

    @property
    def config(self) -> Config:
        """Return a detached copy of the model's fixed inference policy."""
        return resolve_config(self._options.config)

    @contextmanager
    def _operation(self) -> Iterator[None]:
        with self._guard.acquire(), PROCESS_LOCK:
            if self.closed:
                message = "This predictor is closed; load a new model"
                raise ModelClosedError(message)
            yield

    @contextmanager
    def _scope(self) -> Iterator[None]:
        from foldjet.modules.engine.configure import inference_settings

        device_scope = (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with device_scope, inference_settings():
            yield

    def __call__(
        self,
        inputs: Inputs | Input | Mapping[str, Any] | str | Path,
        *,
        samples: int | None = None,
        out: str | Path | None = None,
        ccd_db: str | Path | None = None,
        base_dir: str | Path | None = None,
        verbose: bool = False,
        seed_given: bool = False,
    ) -> PredictionResult:
        """Predict one target with the shared trunk/sampling network lifecycle.

        ``seed_given`` says the seed was chosen by the caller, so an AF3 JSON input's
        ``modelSeeds`` is not read -- including a seed 0 the configuration states
        outright, which it is otherwise indistinguishable from.
        """
        from foldjet.models.io.runtime import predict as execute

        with self._operation():
            plan = plan_prediction(
                inputs,
                model=self.name,
                samples=samples,
                out=out,
                ccd_db=ccd_db,
                base_dir=base_dir,
                verbose=verbose,
                seed_given=seed_given,
                _options=self._options,
            )
            with self._scope():
                results = execute(
                    prepare_prediction(plan),
                    model=self._network,
                    execution=self._execution,
                    language_models=self._language_models,
                    device=self.device,
                )
            if len(results) != 1:
                message = f"Expected one target result, received {len(results)}"
                raise RuntimeError(message)
            return results[0]

    def run_trunk(
        self,
        inputs: Inputs | Input | Mapping[str, Any] | str | Path,
        *,
        recycles: int | None = None,
        seed: int | None = None,
        ccd_db: str | Path | None = None,
        base_dir: str | Path | None = None,
        verbose: bool = False,
    ) -> TrunkState:
        """Prepare inputs and run total trunk passes once, retaining GPU state."""
        from foldjet.data.inputs.validation import validate_inference_seed
        from foldjet.models.io.runtime import run_trunk

        with self._operation():
            if self._options.config.execution.scope == "model":
                message = "Staged inference requires execution.scope=denoiser or trunk"
                raise InputError(message)
            data = self._options.config.model_dump()
            if recycles is not None:
                data["trunk"]["recycles"] = _positive(recycles, "recycles")
            if seed is not None:
                data["trunk_seed"] = validate_inference_seed(seed)
            options = replace(self._options, config=resolve_config(data))
            plan = plan_prediction(
                inputs,
                model=self.name,
                ccd_db=ccd_db,
                base_dir=base_dir,
                verbose=verbose,
                seed_given=seed is not None,  # a batch folds seed 0 as seed 0
                _options=options,
            )
            with self._scope():
                record = run_trunk(
                    prepare_prediction(plan),
                    model=self._network,
                    execution=self._execution,
                    language_models=self._language_models,
                    device=self.device,
                )
            state = TrunkState(self._token, self.name, self.device, record)
            self._states.add(state)
            return state

    def sample_diffusion(
        self,
        trunk: TrunkState,
        *,
        samples: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        out: str | Path | None = None,
    ) -> PredictionResult | DeferredFinish:
        """Sample fresh diffusion trajectories and heads without rerunning a trunk.

        A `DeferredFinish` (``.result()`` -> the PredictionResult) under
        ``execution.deferred_finish``.
        """
        from foldjet.data.inputs.validation import validate_inference_seed
        from foldjet.models.io.paths import output_directory
        from foldjet.models.io.runtime import sample_diffusion

        with self._operation():
            if not isinstance(trunk, TrunkState) or trunk._owner is not self._token:
                message = "A trunk state must belong to this exact loaded predictor"
                raise TrunkStateError(message)
            with trunk._guard.acquire():
                record = trunk._require()
                request = replace(
                    record.request,
                    samples=_positive(samples, "samples")
                    if samples is not None
                    else record.request.samples,
                    steps=_positive(steps, "steps")
                    if steps is not None
                    else record.request.steps,
                    diffusion_seed=validate_inference_seed(seed)
                    if seed is not None
                    else record.request.diffusion_seed,
                    out=output_directory(out) if out is not None else None,
                    write_outputs=out is not None,
                )
                config = request.to_config()
                with self._scope():
                    request = prepare_prediction(
                        PredictionPlan(request, config, self._options.cache)
                    )
                    return sample_diffusion(
                        record, request, model=self._network, execution=self._execution
                    )

    def sample_diffusion_group(
        self,
        trunks: list[TrunkState],
        *,
        samples: int | None = None,
        steps: int | None = None,
        seed: int | None = None,
        atoms_grouped: bool = True,
    ) -> list[PredictionResult | DeferredFinish]:
        """Sample several retained trunks in ONE sampler run.

        The trunks are the trunk_seeds of one input; one result per trunk, in order.
        See `models.io.runtime.sample_diffusion_group`. Raises ``GroupedUnsupported``
        when the model or the engine state cannot serve it; sample the trunks one by
        one then.
        """
        from contextlib import ExitStack

        from foldjet.data.inputs.validation import validate_inference_seed
        from foldjet.models.io.paths import (
            output_directory,  # noqa: F401 - kept parallel with sample_diffusion
        )
        from foldjet.models.io.runtime import sample_diffusion_group

        with self._operation(), ExitStack() as stack:
            for trunk in trunks:
                if not isinstance(trunk, TrunkState) or trunk._owner is not self._token:
                    message = "A trunk state must belong to this exact loaded predictor"
                    raise TrunkStateError(message)
                stack.enter_context(trunk._guard.acquire())
            records = [t._require() for t in trunks]
            first = records[0].request
            request = replace(
                first,
                samples=_positive(samples, "samples")
                if samples is not None
                else first.samples,
                steps=_positive(steps, "steps") if steps is not None else first.steps,
                diffusion_seed=validate_inference_seed(seed)
                if seed is not None
                else first.diffusion_seed,
                out=None,
                write_outputs=False,
            )
            config = request.to_config()
            with self._scope():
                request = prepare_prediction(
                    PredictionPlan(request, config, self._options.cache)
                )
                return sample_diffusion_group(
                    records,
                    request,
                    model=self._network,
                    execution=self._execution,
                    atoms_grouped=atoms_grouped,
                )

    def close(self) -> None:
        """Release weights, auxiliary models and all surviving trunk states."""
        import gc

        with self._guard.acquire(), PROCESS_LOCK:
            for state in self._states:
                state.close()
            self._states.clear()
            self._execution = None
            self._network = None
            self._language_models.clear()
            gc.collect()

    def __enter__(self) -> Self:
        """Own a predictor within a context manager."""
        if self.closed:
            message = "This predictor is closed"
            raise ModelClosedError(message)
        return self

    def __exit__(self, *_: object) -> None:
        """Close the predictor and its retained states on context exit."""
        self.close()


def load_model(
    model: str = "af3",
    config: Config | Mapping[str, Any] | str | Path | None = None,
    *,
    checkpoint: str | Path | None = None,
    engine_cache_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    download: bool = True,
) -> Predictor:
    """Load weights once and return a callable predictor, independent of inputs.

    Without ``checkpoint``, missing weights and the CCD database are downloaded on
    first use; ``download=False`` raises instead.
    """
    from foldjet.models.execution import Execution
    from foldjet.models.loading import load_configured
    from foldjet.modules.engine.configure import inference_settings
    from foldjet.utils.seed import seed_context

    if download and checkpoint is None:
        _provision(model, ccd=True)
    options = _model_options(model, config, checkpoint, engine_cache_dir)
    selected_device = _resolve_device(device)
    options = replace(options, device=selected_device)
    device_scope = (
        torch.cuda.device(selected_device)
        if selected_device.type == "cuda"
        else nullcontext()
    )
    with (
        PROCESS_LOCK,
        device_scope,
        inference_settings(),
        seed_context(options.config.trunk_seed),
    ):
        network = load_configured(
            model, options.checkpoint, options.config, device=selected_device
        )
        execution = Execution(network, model, options.config.execution)
    return Predictor(options, network, execution)


def _provision(model: str, *, ccd: bool, weights: bool = True) -> None:
    """Download a registered model's missing weights (and the default CCD database)."""
    from foldjet.models import registered_models
    from foldjet.models.inference import provision

    if model in registered_models():  # an unknown name gets _model_options' error
        provision(model, weights=weights, ccd=ccd)


def predict(
    inputs: Inputs | Input | Mapping[str, Any] | str | Path,
    config: Config | Mapping[str, Any] | str | Path | None = None,
    *,
    model: str = "af3",
    checkpoint: str | Path | None = None,
    out: str | Path | None = None,
    samples: int | None = None,
    ccd_db: str | Path | None = None,
    base_dir: str | Path | None = None,
    engine_cache_dir: str | Path | None = None,
    verbose: bool = False,
    device: str | torch.device | None = None,
    download: bool = True,
    seed_given: bool = False,
) -> PredictionResult:
    """Predict one target on CUDA and return CPU tensors, CIFs and metadata.

    Inputs are a MiniWorld YAML path, resolved Input, or AlphaFold3 JSON mapping/path.
    Config accepts Config, a mapping or YAML. No prediction files are written unless
    out is supplied; the result can be saved later. Missing MSA fields mean no MSA
    search. Without ``checkpoint``, missing weights and the CCD database are
    downloaded on first use; ``download=False`` raises instead.
    """
    fetch = download and checkpoint is None
    if fetch:
        yaml_input = isinstance(inputs, (str, Path)) and Path(inputs).suffix in {
            ".yaml",
            ".yml",
        }
        # the small CCD database only: what the input says about its chemistry, its
        # seeds and the model's reach is checked below, before the multi-GB weights
        # (`foldjet fold` orders them the same way, see `models.inference.execute`)
        _provision(model, ccd=ccd_db is None and not yaml_input, weights=False)
    inputs = load_inputs(inputs, base_dir=base_dir)
    plan = plan_prediction(
        inputs,
        config,
        model=model,
        checkpoint=checkpoint,
        out=out,
        samples=samples,
        ccd_db=ccd_db,
        base_dir=base_dir,
        engine_cache_dir=engine_cache_dir,
        verbose=verbose,
        seed_given=seed_given,
    )
    if fetch:
        _provision(model, ccd=False)
    with (
        _rank_in_parallel(plan.request.samples),
        load_model(
            model,
            plan.config,
            checkpoint=plan.request.checkpoint,
            engine_cache_dir=plan.engine_cache_dir,
            device=device,
            download=False,
        ) as predictor,
    ):
        return predictor(
            inputs,
            samples=samples,
            out=out,
            ccd_db=ccd_db,
            verbose=verbose,
            seed_given=seed_given,
        )


@contextmanager
def _rank_in_parallel(samples: int) -> Iterator[None]:
    """Rank the samples in forked processes, as the batch worker does (same rows).

    ``eval.ranking.set_executor``; the pool forks here, before the model touches CUDA,
    and lives for this one call.
    """
    import multiprocessing as mp
    import os

    from foldjet.eval import ranking

    if samples < 2 or "fork" not in mp.get_all_start_methods():  # noqa: PLR2004 - one sample ranks in-thread
        yield
        return
    pool = mp.get_context("fork").Pool(min(samples, os.cpu_count() or 1))
    ranking.set_executor(pool)
    try:
        yield
    finally:
        ranking.set_executor(None)
        pool.terminate()
        pool.join()
