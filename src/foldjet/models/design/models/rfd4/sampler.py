"""The RFD4 sampler's per-step work between network calls, as one CUDA graph replay.

Upstream's ``full_simulation`` runs, after every network call, a few dozen small eager
operations (the clean prediction, the vector field, the temporal-score-rescaled Euler
step, the emit masks) and several host reads of device values: ``assert
torch.all(t_element == t)``, ``if t_element > t_lim_ode``, ``if t_element == 0.0`` and the
asserts in ``vf_to_score`` / ``score_to_vf`` each wait for the card. With the network a
single graph replay (:class:`foldjet.models.design.models.rfd4.NetworkRunner`) those reads are what
keeps the card idle between steps: the host cannot launch step k+1 until step k is done.

Here the step time is a host number (it is built from the host schedule), so every
branch is decided on the host, and the arithmetic -- the same upstream expressions on the
same values -- is captured once per (shape, branch) and replayed. The Gaussian draw stays
eager and in upstream's order, so the random stream is upstream's. The result equals the
eager path exactly. ``runtime.off=sampler`` switches it off. Anything this module does not
cover (guidance, trajectories, the ``sc`` mode, a network that is not a graph) runs the
upstream loop.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Set by the loop below for the steps whose network outputs it consumes at once: the
#: network runner then hands out its graph's own output tensors instead of clones.
RAW_OUTPUTS = False

#: Captured state per layout, for the life of the process.
_BUNDLES: dict[tuple, _Bundle] = {}


def _f32(value: float) -> np.float32:
    return np.float32(value)


class _Bundle:
    """Static buffers and the captured step graphs for one layout."""

    def __init__(self, fm: Any, x: dict, nn_out: dict, masks: dict) -> None:
        self.fm = fm
        device = next(iter(x.values())).device
        self.x = {dm: torch.empty_like(v) for dm, v in x.items()}
        self.t = {dm: torch.empty(v.shape[0], device=device) for dm, v in x.items()}
        self.emit = {dm: torch.empty_like(m) for dm, m in masks.items()}
        self.nn = {
            dm: {k: torch.empty_like(v) for k, v in nn_out[dm].items()} for dm in x
        }
        self.eps = {dm: torch.empty_like(v) for dm, v in x.items()}
        # per mode: dt, gt, std of the Gaussian
        self.p = torch.zeros(len(x), 3, device=device)
        self.graphs: dict[tuple, torch.cuda.CUDAGraph] = {}

    def load(self, x: dict, masks: dict) -> None:
        for dm, v in x.items():
            self.x[dm].copy_(v)
            self.emit[dm].copy_(masks[dm])

    def take(self, nn_out: dict) -> None:
        mine, theirs = [], []
        for dm, parts in self.nn.items():
            for k, buf in parts.items():
                mine.append(buf)
                theirs.append(nn_out[dm][k])
        torch._foreach_copy_(mine, theirs)

    def _step(
        self, variants: tuple[str, ...], params: tuple[dict, ...], guidance_w: float
    ) -> None:
        """Upstream's post-network arithmetic of one step, written into ``self.x``."""
        from rfproteina.flow_matching.rdn_flow_matcher import compute_tsr_ratio

        fm = self.fm
        out = {}
        for i, dm in enumerate(fm.data_modes):
            bfm = fm.base_flow_matchers[dm]
            x_t, t, emit = self.x[dm], self.t[dm], self.emit[dm]
            nn = dict(self.nn[dm])
            nn = bfm.nn_out_add_clean_sample_prediction(
                x_t=x_t, t=t, emit_mask=emit, nn_out=nn
            )
            nn = bfm.nn_out_add_simulation_tensor(
                x_t=x_t, t=t, emit_mask=emit, nn_out=nn
            )
            nn = bfm.nn_out_add_guided_simulation_tensor(nn, None, guidance_w)
            v = nn["v_guided"] if bfm.guidance_enabled else nn["v"]
            dt, gt, std = self.p[i, 0], self.p[i, 1], self.p[i, 2]
            variant = variants[i]
            if variant == "vf":
                delta_x = v * dt
            elif variant == "zero":
                delta_x = torch.zeros_like(v) * dt
            else:
                ssp = params[i]
                t_element = t.flatten()[0]
                tsr_ratio = compute_tsr_ratio(
                    t_element, ssp.get("tsr_k", 1.0), ssp.get("tsr_sigma", 1.0)
                )
                tt = t[..., None, None]
                score = (tt * v - x_t) / (1.0 - t)[..., None, None]
                scaled_score = score * tsr_ratio
                v_scaled = (x_t + (1.0 - tt) * scaled_score) / tt
                if variant == "ode":
                    delta_x = v_scaled * dt
                else:
                    delta_x = (v_scaled + gt * scaled_score) * dt + std * self.eps[dm]
            x_next = x_t + delta_x
            x_next = bfm._apply_emit_mask(x_next, emit)
            if ssp_center(params[i]):
                x_next = bfm._force_zero_com(x_next, emit)
            out[dm] = x_next * emit[..., None].to(x_next.dtype)
        for dm, value in out.items():
            self.x[dm].copy_(value)

    def replay(
        self, variants: tuple[str, ...], params: tuple[dict, ...], guidance_w: float
    ) -> None:
        graph = self.graphs.get(variants)
        if graph is None:
            from foldjet.models.design.shared.graphs import capture_step

            saved = {dm: v.clone() for dm, v in self.x.items()}

            def restore() -> (
                None
            ):  # the warm-up writes the state: nothing is written for good
                for dm, v in saved.items():
                    self.x[dm].copy_(v)

            graph, _ = capture_step(
                lambda: self._step(variants, params, guidance_w),
                warmup=1,
                reset=restore,
                static=None,
                model="rfd4",
            )
            self.graphs[variants] = graph
        graph.replay()


def ssp_center(ssp: dict) -> bool:
    return bool(ssp["center_every_step"])


def _supported(
    fm: Any,
    sampling_model_args: dict,
    guidance_model: Any,
    save_every: int,
    guidance_w: float,
) -> bool:
    from rfproteina.flow_matching.rdn_flow_matcher import RDNFlowMatcher

    if guidance_model is not None or save_every > 0 or guidance_w != 1.0:
        return False
    for dm in fm.data_modes:
        if not isinstance(fm.base_flow_matchers[dm], RDNFlowMatcher):
            return False
        if sampling_model_args[dm]["simulation_step_params"]["sampling_mode"] not in {
            "vf",
            "vf_tsr",
        }:
            return False
    return True


def _variant(ssp: dict, t_value: np.float32) -> str:
    """The branch upstream's ``simulation_step`` takes at this time (a float32 compare)."""
    if ssp["sampling_mode"] == "vf":
        return "vf"
    if t_value == _f32(0.0):
        return "zero"
    if t_value > _f32(ssp["t_lim_ode"]) or t_value < _f32(ssp["t_lim_ode_below"]):
        return "ode"
    return "sde"


@contextlib.contextmanager
def fused_sampler() -> Iterator[None]:
    """Replace ``ProductSpaceFlowMatcher.full_simulation`` for the cases covered here."""
    from rfproteina.flow_matching import product_space_flow_matcher as psfm
    from rfproteina.model_masks import compute_flow_emit_masks

    cls = psfm.ProductSpaceFlowMatcher
    upstream = cls.full_simulation

    def full_simulation(
        self: Any,
        batch: dict,
        predict_for_sampling: Any,
        recycle_depths: Any,
        nsteps: int,
        nsamples: int,
        n: int,
        sampling_model_args: dict,
        device: torch.device,
        save_trajectory_every: int = 0,
        dump_noisy_trajectories: bool = False,
        guidance_w: float = 1.0,
        guidance_model: Any = None,
    ) -> Any:
        global RAW_OUTPUTS  # noqa: PLW0603
        from foldjet.models.design.models import rfd4

        if (
            not rfd4.NETWORK_GRAPHS
            or not _supported(
                self,
                sampling_model_args,
                guidance_model,
                save_trajectory_every,
                guidance_w,
            )
            or len(recycle_depths) != nsteps
        ):
            return upstream(
                self,
                batch,
                predict_for_sampling,
                recycle_depths,
                nsteps,
                nsamples,
                n,
                sampling_model_args,
                device,
                save_trajectory_every,
                dump_noisy_trajectories,
                guidance_w,
                guidance_model,
            )
        padding_mask = batch["padding_mask"]
        if padding_mask.dtype != torch.bool or padding_mask.shape != (nsamples, n):
            return upstream(
                self,
                batch,
                predict_for_sampling,
                recycle_depths,
                nsteps,
                nsamples,
                n,
                sampling_model_args,
                device,
                save_trajectory_every,
                dump_noisy_trajectories,
                guidance_w,
                guidance_model,
            )

        plan = _plan(self, nsteps, sampling_model_args, device)
        if plan is None:
            return upstream(
                self,
                batch,
                predict_for_sampling,
                recycle_depths,
                nsteps,
                nsamples,
                n,
                sampling_model_args,
                device,
                save_trajectory_every,
                dump_noisy_trajectories,
                guidance_w,
                guidance_model,
            )
        modes, ssps, t_host, variants, p_all = plan

        with torch.no_grad():
            coord_cond_mask = batch.get("coord_cond_mask")
            groups = psfm.extract_groups(batch)
            flow_emit_masks = compute_flow_emit_masks(batch)
            x = self.sample_noise(
                n,
                shape=(nsamples,),
                device=device,
                emit_masks=flow_emit_masks,
                training=False,
                coord_cond_mask=coord_cond_mask,
                groups=groups,
            )
            x = self.apply_flow_emit_masks(x, batch)

            bundle = None
            nn_out = None
            try:
                for step in range(nsteps):
                    last = step == nsteps - 1
                    if bundle is not None:
                        pass
                    t = {
                        dm: torch.full(
                            (nsamples,), float(t_host[step, i]), device=device
                        )
                        for i, dm in enumerate(modes)
                    }
                    batch["x_t"] = x if bundle is None else bundle.x
                    batch["t"] = t
                    RAW_OUTPUTS = not last
                    try:
                        nn_out = predict_for_sampling(
                            batch, mode="full", recycle_depth=recycle_depths[step]
                        )
                    finally:
                        RAW_OUTPUTS = False
                    if bundle is None:
                        key = (
                            nsamples,
                            n,
                            tuple(modes),
                            tuple((dm, tuple(v.shape), v.dtype) for dm, v in x.items()),
                            tuple(
                                (dm, k, tuple(v.shape), v.dtype)
                                for dm in modes
                                for k, v in sorted(nn_out[dm].items())
                            ),
                        )
                        bundle = _BUNDLES.get(key)
                        if bundle is None:
                            bundle = _BUNDLES[key] = _Bundle(
                                self, x, nn_out, flow_emit_masks
                            )
                        bundle.fm = self
                        bundle.load(x, flow_emit_masks)
                        rfd4.CHANGING_LEAVES = frozenset(
                            id(v) for v in (*bundle.x.values(), *bundle.t.values())
                        )
                    bundle.take(nn_out)
                    for _i, dm in enumerate(modes):
                        bundle.t[dm].copy_(t[dm])
                    bundle.p.copy_(p_all[step])
                    for i, dm in enumerate(modes):
                        if variants[step][i] == "sde":
                            bundle.eps[dm].normal_()
                    bundle.replay(variants[step], ssps, guidance_w)
                    # the network read ``batch['x_t']`` (the bundle's) before this replay
            finally:
                RAW_OUTPUTS = False
                rfd4.CHANGING_LEAVES = None
            x_final = {dm: v.clone() for dm, v in bundle.x.items()}
            insertion = (
                nn_out["insertion"]["logits"].detach()
                if "insertion" in nn_out and "logits" in nn_out["insertion"]
                else None
            )
            sequence = (
                nn_out["sequence"]["logits"].detach()
                if "sequence" in nn_out and "logits" in nn_out["sequence"]
                else None
            )
            return x_final, {
                "trajectory_steps": [],
                "insertion_logits": insertion,
                "sequence_logits": sequence,
            }

    cls.full_simulation = full_simulation
    try:
        yield
    finally:
        cls.full_simulation = upstream


# ---------------------------------------------------------------------------------------
# The two features upstream recomputes on the host at every step with host reads
# ---------------------------------------------------------------------------------------


def coord_group_forward(upstream: Any) -> Any:
    """``CoordGroupSeqFeat.forward`` without its per-step host reads.

    Upstream relabels the coordinate groups by ``torch.randperm`` at every step, and gets
    the groups with ``unique`` and two boolean-mask index operations, each of which waits
    for the card. The groups are the design's, not the step's: the positions, the ranks
    (``unique``'s inverse) and the count are read once per design, and each step draws
    ``torch.randperm(count)`` -- the same call, so the same random stream -- and gathers.
    """
    from rfproteina.nn import feature_factory as ff

    unknown = ff.C_CRDGRP.UNKNOWN_COORDS
    memo: dict = {}

    def forward(self: Any, batch: dict) -> torch.Tensor:
        groups = batch[ff.C_CRDGRP.full_name]
        held = memo.get("held")
        if (
            held is None or held[0] is not groups
        ):  # kept alive here, so its identity is its own
            base = groups.long()
            known = base != unknown
            positions = known.reshape(-1).nonzero().squeeze(1)
            unique, inverse = torch.unique(
                base.reshape(-1)[positions], return_inverse=True
            )
            held = memo["held"] = (
                groups,
                base,
                positions,
                inverse,
                int(unique.numel()),
            )
        _, base, positions, inverse, count = held
        out = base.clone()
        if positions.numel():
            permuted = torch.randperm(count, device=base.device)
            out.view(-1)[positions] = permuted[inverse]
        else:
            torch.randperm(0, device=base.device)
        return out.float()

    forward.upstream = upstream  # type: ignore[attr-defined]
    return forward


@contextlib.contextmanager
def host_free_features() -> Iterator[None]:
    """Run ``CoordGroupSeqFeat`` without its host reads (see :func:`coord_group_forward`)."""
    from rfproteina.nn import feature_factory as ff

    cls = ff.CoordGroupSeqFeat
    upstream = cls.forward
    cls.forward = coord_group_forward(upstream)
    try:
        yield
    finally:
        cls.forward = upstream


def route_chirality(network: torch.nn.Module, batch: dict) -> None:
    """Put ``ChiralitySeqFeat`` on the engine's ``align_chirality`` kernel while the batch is one the
    kernel serves (it then runs inside the graph, with no host reads), else back on upstream's code
    (computed on the host before every replay). Called before each capture.
    """
    from foldjet_engine.modules import rfd4_seqfeat as seqfeat

    def get(mapping: Any, key: str) -> Any:
        return mapping[key] if mapping is not None and key in mapping else None

    chir, frames, owners = (
        get(batch, "chirality"),
        get(batch, "chiral_frame_atoms"),
        get(batch, "chiral_slot_owner"),
    )
    valid, xt = get(batch, "padding_mask"), get(get(batch, "x_t"), "bb_ca")
    served = not (
        chir is None
        or frames is None
        or owners is None
        or valid is None
        or xt is None
        or not chir.is_cuda
        or seqfeat._ops().supported(chir.device)
        or frames.dtype != torch.int64
        or owners.dtype != torch.int64
        or valid.dtype != torch.bool
        or frames.dim() != 4
        or frames.shape[-1] > 8
        or chir.dim() != 3
        or chir.shape[-1] != 3 * frames.shape[2]
    )
    for module in network.modules():
        if type(module).__name__ != "ChiralitySeqFeat":
            continue
        if served:
            seqfeat._connect_chirality(module)
        elif getattr(module, "_foldjet_upstream_forward", None) is not None:
            module.forward = module._foldjet_upstream_forward
            del module._foldjet_upstream_forward
            module._foldjet_graph_safe = False


#: The host numbers of a run's steps, per (schedule, device): the same for every design.
_PLANS: dict[tuple, tuple | None] = {}


def _plan(
    fm: Any, nsteps: int, sampling_model_args: dict, device: torch.device
) -> tuple | None:
    """The schedule's host numbers as upstream computes them (``None``: a case upstream's loop must run)."""
    key = (nsteps, repr(sampling_model_args), str(device), tuple(fm.data_modes))
    if key in _PLANS:
        return _PLANS[key]
    ts, gt = fm.sample_schedule(nsteps=nsteps, sampling_model_args=sampling_model_args)
    modes = list(fm.data_modes)
    ssps = tuple(sampling_model_args[dm]["simulation_step_params"] for dm in modes)
    table = np.zeros((nsteps, len(modes), 3), dtype=np.float32)
    t_host = np.zeros((nsteps, len(modes)), dtype=np.float32)
    variants = []
    plan: tuple | None
    for step in range(nsteps):
        row = []
        for i, dm in enumerate(modes):
            dt = ts[dm][step + 1] - ts[dm][step]
            gt_step = gt[dm][step]
            ssp = ssps[i]
            sc = ssp["sc_scale_noise"]
            if sc < 0 or gt_step < 0:
                _PLANS[key] = None
                return None
            std = torch.sqrt(torch.as_tensor(2 * gt_step * sc * dt))
            table[step, i] = (float(dt), float(gt_step), float(std))
            t_host[step, i] = float(ts[dm][step])
            row.append(_variant(ssp, t_host[step, i]))
        variants.append(tuple(row))
    p_all = torch.from_numpy(table).to(device)
    plan = (modes, ssps, t_host, variants, p_all)
    _PLANS[key] = plan
    return plan


# ---------------------------------------------------------------------------------------
# The autoencoder's encoder (before the first step) and decoder (after the last)
# ---------------------------------------------------------------------------------------

#: Layouts captured per autoencoder network; a design set that keeps making new ones runs eager.
AE_LAYOUTS = 16


@contextlib.contextmanager
def graphed_autoencoder() -> Iterator[None]:
    """Replay the autoencoder's encoder and decoder forwards from CUDA graphs.

    Both run once per design as ~1300 small eager launches (feature code, ten transformer
    blocks, heads) with the card idle between them: ~125 ms before the first sampler step
    and ~25 ms after the last of ~1.3 s. Each is captured once per batch layout, as the
    sampling network is (:class:`foldjet.models.design.models.rfd4.NetworkRunner`); the encoder's random
    draw stays on the generator's stream (the capture puts the state back). A call that cannot
    be captured runs as before. ``runtime.off=aegraph`` switches it off.
    """
    from rfproteina.partial_autoencoder.autoencoder import AutoEncoder

    from foldjet.models.design.models import rfd4

    cls = AutoEncoder
    upstream_init = cls.encode
    stubs = ("rfproteina.nn.feature_factory", "rfproteina.partial_autoencoder.decoder")

    def runner(self: Any, name: str, network: torch.nn.Module) -> Any:
        held = self.__dict__.get(name)
        if held is None:
            call = network.forward
            held = rfd4.NetworkRunner(
                self, call=call, root=network, stubs=stubs, cap=AE_LAYOUTS
            )
            self.__dict__[name] = held
            network.__dict__["forward"] = lambda batch, held=held: held(batch)
        return held

    def encode(self: Any, batch: dict) -> Any:
        if rfd4.NETWORK_GRAPHS:
            if not self.__dict__.get("_foldjet_ae_enc_connected"):
                try:
                    from foldjet_engine.modules import rfd4_ae

                    rfd4_ae.connect(self.encoder)
                except Exception:  # noqa: BLE001, S110 - connecting the encoder is optional
                    pass
                self.__dict__["_foldjet_ae_enc_connected"] = True
            runner(self, "_foldjet_encoder_graphs", self.encoder)
        return self.encoder(batch)

    def decode(self: Any, batch: dict, required_atom_mask: Any = None) -> Any:
        if rfd4.NETWORK_GRAPHS:
            if not self.__dict__.get("_foldjet_ae_dec_connected"):
                try:
                    from foldjet_engine.modules import rfd4_ae

                    rfd4_ae.connect(self.decoder)
                except Exception:  # noqa: BLE001, S110 - connecting the decoder is optional
                    pass
                self.__dict__["_foldjet_ae_dec_connected"] = True
            runner(self, "_foldjet_decoder_graphs", self.decoder)
        return decode_upstream(self, batch, required_atom_mask)

    decode_upstream = cls.decode
    cls.encode, cls.decode = encode, decode
    try:
        yield
    finally:
        cls.encode, cls.decode = upstream_init, decode_upstream


@contextlib.contextmanager
def cached_output_dirs() -> Iterator[None]:
    """``design_output_dir`` without resolving the run's output directory for every design.

    Upstream resolves the base and the design's directory on every call (path components
    looked up one by one on the shared file system: ~5 ms a design, on the main thread, with
    the card idle). The base is resolved once per path; the design's directory is a plain
    child of it unless it is a link (one ``lstat`` tells), and then upstream's own check runs.
    """
    import os
    import sys
    from pathlib import Path

    from rfproteina.utils import common

    original = common.design_output_dir
    resolved: dict[str, Path] = {}

    def design_output_dir(base_dir: Any, design_id: str) -> Path:
        base = Path(base_dir)
        key = str(base)
        top = resolved.get(key)
        child = base / common.validate_design_id(design_id)
        if top is None or os.path.islink(child):
            result = original(base_dir, design_id)
            resolved[key] = base.resolve()
            return result
        return child

    patched = [
        m
        for m in list(sys.modules.values())
        if getattr(m, "design_output_dir", None) is original
    ]
    for module in patched:
        module.design_output_dir = design_output_dir
    try:
        yield
    finally:
        for module in patched:
            module.design_output_dir = original


#: The run's seed, set when the dataset is built (before any worker starts, so workers inherit it).
RUN_SEED: int | None = None


def sample_index(example_id: str) -> int | None:
    """``i`` of a replicate id ``<name>_<i>``, or None for an id that is not one."""
    tail = example_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


@contextlib.contextmanager
def sample_streams() -> Iterator[None]:
    """Every random draw of design ``i`` is a function of ``(run seed, i)`` only.

    Upstream draws the length ("50-120"), the conditioning, the initial noise, the step
    noise, the encoder's noise and the coordinate groups' permutations from process-wide
    streams that run on from one design to the next, so design ``i`` depends on how many
    designs came before it in its worker and in the main process (a run of 32 and a run of
    128 differ from the first design on). Here the dataset's ``__getitem__`` (the worker's
    draws: length, conditioning) and ``Proteina.predict_step`` (the main process's draws)
    each start from ``foldjet.runtime.utils.seed.sample_seed(run_seed, i)``. ``i`` is the replicate
    index of the example id, not a position in the (sorted, sharded, batched) dataset, so
    the length sort, the bucket padding and the batch composition do not enter. One design
    to a batch (the command's ``batch_size=1``); a larger batch leaves the stream alone.
    """
    from rfproteina import generate
    from rfproteina.inference_utils.datasets import ConditionSpecDataset
    from rfproteina.proteina import Proteina

    from foldjet.runtime.utils.seed import sample_seed, seed_all

    global RUN_SEED  # noqa: PLW0603
    build = generate.get_dataset_from_cfg
    getitem = ConditionSpecDataset.__getitem__
    predict = Proteina.predict_step

    def get_dataset_from_cfg(cfg: Any, job_id: int) -> Any:
        global RUN_SEED  # noqa: PLW0603
        RUN_SEED = int(cfg.seed) if cfg.get("seed") is not None else None
        return build(cfg, job_id)

    def __getitem__(self: Any, idx: int) -> Any:  # noqa: N807
        index = sample_index(self.idx_to_id(idx))
        if RUN_SEED is not None and index is not None:
            seed_all(
                sample_seed(RUN_SEED, index)
            )  # a worker's own streams; no restore needed
        return getitem(self, idx)

    def predict_step(self: Any, batch: dict, batch_idx: int) -> Any:
        ids = batch.get("example_id_batch") or []
        if RUN_SEED is not None and len(ids) == 1:
            index = sample_index(ids[0])
            if index is not None:
                seed_all(sample_seed(RUN_SEED, index))
        return predict(self, batch, batch_idx)

    generate.get_dataset_from_cfg = get_dataset_from_cfg
    ConditionSpecDataset.__getitem__ = __getitem__
    Proteina.predict_step = predict_step
    try:
        yield
    finally:
        generate.get_dataset_from_cfg = build
        ConditionSpecDataset.__getitem__ = getitem
        Proteina.predict_step = predict
        RUN_SEED = None
