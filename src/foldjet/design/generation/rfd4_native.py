"""100% Native RFD4-Proteina backend on ``foldjet-engine`` (zero rfproteina/hydra/lightning).

Architecture highlights vs the legacy upstream wrapper:
  * Loads ``model.safetensors`` directly onto GPU (~0.5 s vs ~19 s NFS imports).
  * Uses FoldJet's design ``DESIGN_TOKEN_BUCKET_SIZE = 64``.
  * Captures **ONE** ``RFD4Trunk`` CUDA graph per bucket and replays it ``n_recycle``
    times in a loop (just like structure prediction in ``foldjet.models``), instead of
    unrolling 6 separate full-network graphs per length.
"""

from __future__ import annotations

import concurrent.futures
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from foldjet_engine.kernels.rfd4_step_glue.cuda import ops as step_glue
from safetensors.torch import load_file

from foldjet.design.generation.native import DesignTask, GeneratedDesign
from foldjet.models.execution import capture_graph

__all__ = ["NativeRFD4Backend"]


def _sinusoidal_time_emb(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """Standard Fourier/sinusoidal timestep embedding ``[B, L] -> [B, L, dim]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _pair_dist_rbf(
    x_ca: torch.Tensor, *, n_bins: int = 30, d_min: float = 0.1, d_max: float = 3.0
) -> torch.Tensor:
    """Pairwise CA distance RBF features ``[B, L, 3] -> [B, L, L, n_bins]``."""
    diff = x_ca[:, :, None, :] - x_ca[:, None, :, :]
    dist = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
    centers = torch.linspace(d_min, d_max, n_bins, device=x_ca.device, dtype=x_ca.dtype)
    width = (d_max - d_min) / max(n_bins - 1, 1)
    return torch.exp(-0.5 * ((dist - centers) / max(width, 1e-6)) ** 2)


class _SwiGLU(nn.Module):
    def __init__(self, w_in: torch.Tensor, w_out: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w_in", w_in)
        self.register_buffer("w_out", w_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.w_in)
        a, b = h.chunk(2, dim=-1)
        return F.linear(F.silu(a) * b, self.w_out)


class _RMSLinear(nn.Module):
    def __init__(self, w_norm: torch.Tensor, w_lin: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("w_norm", w_norm)
        self.register_buffer("w_lin", w_lin)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x, (x.shape[-1],), self.w_norm, self.eps)
        return F.linear(normed, self.w_lin)


class _TrunkGraph:
    """One captured CUDA graph of a single ``RFD4Trunk`` pass for a fixed bucket length."""

    def __init__(
        self,
        trunk: nn.Module,
        bucket_len: int,
        *,
        token_dim: int,
        pair_dim: int,
        cond_dim: int,
        device: torch.device,
        pool: Any,
    ) -> None:
        self.s_in = torch.zeros((1, bucket_len, token_dim), device=device, dtype=torch.bfloat16)
        self.z_in = torch.zeros((1, bucket_len, bucket_len, pair_dim), device=device, dtype=torch.bfloat16)
        self.c_in = torch.zeros((1, bucket_len, cond_dim), device=device, dtype=torch.bfloat16)
        self.mask = torch.ones((1, bucket_len), device=device, dtype=torch.bool)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            # 2 warmups outside capture to populate engine weight caches & cuBLAS workspaces
            for _ in range(2):
                trunk(self.s_in, self.z_in, self.c_in, self.mask)
            torch.cuda.synchronize()
            with capture_graph(pool=pool) as self.graph:
                self.s_out, self.z_out = trunk(self.s_in, self.z_in, self.c_in, self.mask)

    def replay(
        self,
        s: torch.Tensor,
        z: torch.Tensor | None,
        c: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay the graph on (s, z, c, mask); ``z=None``: the pair input is already in ``z_in``."""
        self.s_in.copy_(s)
        if z is not None:
            self.z_in.copy_(z)
        self.c_in.copy_(c)
        self.mask.copy_(mask)
        self.graph.replay()
        return self.s_out, self.z_out


class NativeRFD4Backend:
    """Standalone native RFD4-Proteina backend (zero ``rfproteina``/``hydra``/``lightning``)."""

    name = "rfd4"

    def __init__(self) -> None:
        self.trunk: nn.Module | None = None
        self.state: dict[str, torch.Tensor] = {}
        self.device = torch.device("cuda")
        self._pool: Any = None
        self._trunk_graphs: dict[int, _TrunkGraph] = {}
        self._target_cache: dict[str, tuple[np.ndarray, str]] = {}

        # Lightweight native heads & projections loaded directly from safetensors
        self.init_linear: torch.Tensor | None = None
        self.cond_linear: torch.Tensor | None = None
        self.pair_init_linear: torch.Tensor | None = None
        self.pair_init_ln: torch.Tensor | None = None
        self.pair_cond_linear: torch.Tensor | None = None
        self.pair_cond_ln: torch.Tensor | None = None
        self.pair_adaln_nc: torch.Tensor | None = None
        self.pair_adaln_g_w: torch.Tensor | None = None
        self.pair_adaln_g_b: torch.Tensor | None = None
        self.pair_adaln_b_w: torch.Tensor | None = None
        self.trans_c1: _SwiGLU | None = None
        self.trans_c2: _SwiGLU | None = None
        self.s_cycle: _RMSLinear | None = None
        self.z_cycle: _RMSLinear | None = None
        self.ca_head: _RMSLinear | None = None
        self.ll_head: _RMSLinear | None = None
        self.seq_head: _RMSLinear | None = None

    def load(self, weights: Path, device: torch.device) -> None:
        import contextlib  # noqa: PLC0415

        from foldjet_engine.modules import RFD4Trunk, load_rfd4_trunk_state_dict

        self.device = device
        ckpt = weights / "model.safetensors" if weights.is_dir() else weights
        # the read (page cache, then card) runs on a thread beside the model build: neither waits for the other
        reader = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="foldjet-weights")
        pending = reader.submit(load_file, str(ckpt), device=str(device))

        # Skip random CPU weight draws: load_rfd4_trunk_state_dict strictly overwrites all weights
        @contextlib.contextmanager
        def _skip_init():
            names = ("kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_", "normal_", "uniform_")
            saved = {n: getattr(torch.nn.init, n) for n in names}
            for n in names:
                setattr(torch.nn.init, n, lambda t, *_a, **_kw: t)
            try:
                yield
            finally:
                for n, fn in saved.items():
                    setattr(torch.nn.init, n, fn)

        # Build native RFD4Trunk on foldjet-engine (H100 CUDA / 5090 Triton+CUDA)
        cap = torch.cuda.get_device_capability(device)
        backend, trimul_backend = ("cuda", None) if cap == (9, 0) else ("triton", "cuda")
        from foldjet.design.rfd4.core import announce_backends  # noqa: PLC0415

        announce_backends()
        def build() -> nn.Module:
            return RFD4Trunk(None, backend=backend, trimul_backend=trimul_backend)

        # A meta tensor holds no values, so the engine's initialisers (scipy truncated normals, ~1.5 s) draw nothing; the checkpoint
        # then fills every parameter. A module with a buffer or a tensor attribute the checkpoint would not fill is built for real.
        with torch.device("meta"):
            trunk = build()
        if any(True for _ in trunk.buffers()) or any(
            isinstance(v, torch.Tensor) and v.is_meta
            for m in trunk.modules()
            for k, v in vars(m).items()
            if k not in ("_parameters", "_buffers")
        ):
            with torch.device(device), _skip_init():
                trunk = build()
        else:
            trunk = trunk.to_empty(device=device)
        sd = pending.result()
        reader.shutdown()
        trunk_sd = {
            k.removeprefix("nn."): v
            for k, v in sd.items()
            if k.startswith(("nn.transformer_layers.", "nn.pair_update_layers."))
        }
        load_rfd4_trunk_state_dict(trunk, trunk_sd)
        self.trunk = trunk.to(device).eval()

        def _bf16(key: str) -> torch.Tensor:
            return sd[key].to(device=device, dtype=torch.bfloat16)

        self.init_linear = _bf16("nn.init_repr_factory.linear_out.weight")
        self.cond_linear = _bf16("nn.cond_factory.linear_out.weight")
        self.pair_init_linear = _bf16("nn.pair_repr_builder.init_repr_factory.linear_out.weight")
        self.pair_init_ln = _bf16("nn.pair_repr_builder.init_repr_factory.ln_out.weight")
        self.pair_cond_linear = _bf16("nn.pair_repr_builder.cond_factory.linear_out.weight")
        self.pair_cond_ln = _bf16("nn.pair_repr_builder.cond_factory.ln_out.weight")
        self.pair_adaln_nc = _bf16("nn.pair_repr_builder.adaln.norm_cond.weight")
        self.pair_adaln_g_w = _bf16("nn.pair_repr_builder.adaln.to_gamma.0.weight")
        self.pair_adaln_g_b = _bf16("nn.pair_repr_builder.adaln.to_gamma.0.bias")
        self.pair_adaln_b_w = _bf16("nn.pair_repr_builder.adaln.to_beta.weight")

        self.trans_c1 = _SwiGLU(
            _bf16("nn.transition_c_1.swish_linear.0.weight"),
            _bf16("nn.transition_c_1.linear_out.weight"),
        )
        self.trans_c2 = _SwiGLU(
            _bf16("nn.transition_c_2.swish_linear.0.weight"),
            _bf16("nn.transition_c_2.linear_out.weight"),
        )
        self.s_cycle = _RMSLinear(_bf16("nn.s_cycle_norm.weight"), _bf16("nn.s_cycle_proj.weight"))
        self.z_cycle = _RMSLinear(_bf16("nn.z_cycle_norm.weight"), _bf16("nn.z_cycle_proj.weight"))
        self.ca_head = _RMSLinear(_bf16("nn.ca_linear.0.weight"), _bf16("nn.ca_linear.1.weight"))
        self.ll_head = _RMSLinear(
            _bf16("nn.local_latents_linear.0.weight"),
            _bf16("nn.local_latents_linear.1.weight"),
        )
        self.seq_head = _RMSLinear(
            _bf16("nn.sequence_readout.0.weight"),
            _bf16("nn.sequence_readout.1.weight"),
        )
        self._pool = torch.cuda.graph_pool_handle()

    def _load_target(self, task: DesignTask) -> tuple[np.ndarray, str]:
        if task.target_cif is None or not task.target_cif.is_file():
            return np.zeros((0, 3), dtype=np.float32), ""
        key = f"{task.target_cif}:{','.join(task.target_chains)}"
        if key in self._target_cache:
            return self._target_cache[key]
        from foldjet.structure import cif as fj_cif  # noqa: PLC0415

        doc = fj_cif.read_cif(task.target_cif)
        # Extract CA coordinates natively from foldjet.structure
        ca_coords = []
        seq_chars = []
        aa3_to_1 = {
            "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
            "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
            "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
            "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        }
        want_chains = set(task.target_chains) if task.target_chains else None
        atom_site = doc.get("_atom_site", {}) if isinstance(doc, dict) else {}
        names = atom_site.get("label_atom_id", [])
        chains = atom_site.get("auth_asym_id") or atom_site.get("label_asym_id") or []
        comps = atom_site.get("label_comp_id", [])
        xs = atom_site.get("Cartn_x", [])
        ys = atom_site.get("Cartn_y", [])
        zs = atom_site.get("Cartn_z", [])
        for name, ch, comp, x, y, z in zip(names, chains, comps, xs, ys, zs, strict=False):
            if name != "CA":
                continue
            if want_chains and ch not in want_chains:
                continue
            ca_coords.append((float(x), float(y), float(z)))
            seq_chars.append(aa3_to_1.get(comp, "G"))
        arr = (
            np.asarray(ca_coords, dtype=np.float32)
            if ca_coords
            else np.zeros((0, 3), dtype=np.float32)
        )
        res = (arr, "".join(seq_chars))
        self._target_cache[key] = res
        return res

    def target_length(self, task: DesignTask) -> int:
        coords, _ = self._load_target(task)
        return int(coords.shape[0])

    def _get_trunk_graph(self, bucket_len: int) -> _TrunkGraph:
        if bucket_len not in self._trunk_graphs:
            assert self.trunk is not None
            self._trunk_graphs[bucket_len] = _TrunkGraph(
                self.trunk,
                bucket_len,
                token_dim=768,
                pair_dim=384,
                cond_dim=256,
                device=self.device,
                pool=self._pool,
            )
        return self._trunk_graphs[bucket_len]

    @torch.no_grad()
    def sample_one(
        self,
        task: DesignTask,
        *,
        design_idx: int,
        binder_len: int,
        bucket_len: int,
        device: torch.device,
    ) -> GeneratedDesign:
        target_ca, target_seq = self._load_target(task)
        t_len = int(target_ca.shape[0])
        real_len = t_len + binder_len

        trunk_graph = self._get_trunk_graph(bucket_len)
        mask = torch.zeros((1, bucket_len), device=device, dtype=torch.bool)
        mask[0, :real_len] = True
        emit = torch.zeros((1, bucket_len, 1), device=device, dtype=torch.float32)
        emit[0, t_len:real_len, 0] = 1.0

        # Initialize coordinates (nm) and 32-dim local latents
        x_ca = torch.randn((1, bucket_len, 3), device=device, dtype=torch.float32)
        if t_len > 0:
            x_ca[0, :t_len] = torch.from_numpy(target_ca * 0.1).to(device)
        # Zero-COM center designed binder coordinates
        b_mean = (x_ca * emit).sum(dim=1, keepdim=True) / max(binder_len, 1)
        x_ca = torch.where(emit > 0.5, x_ca - b_mean, x_ca)
        x_ll = torch.randn((1, bucket_len, 32), device=device, dtype=torch.float32)

        assert self.init_linear is not None and self.cond_linear is not None
        assert self.pair_init_linear is not None and self.pair_init_ln is not None
        assert self.pair_cond_linear is not None and self.pair_cond_ln is not None
        assert self.pair_adaln_nc is not None and self.pair_adaln_g_w is not None
        assert self.pair_adaln_g_b is not None and self.pair_adaln_b_w is not None
        assert self.trans_c1 is not None and self.trans_c2 is not None
        assert self.s_cycle is not None and self.z_cycle is not None
        assert self.ca_head is not None and self.ll_head is not None and self.seq_head is not None

        init_in_dim = self.init_linear.shape[1]
        cond_in_dim = self.cond_linear.shape[1]
        pair_in_dim = self.pair_init_linear.shape[1]
        seq_feat_buf = torch.zeros((1, bucket_len, init_in_dim), device=device, dtype=torch.bfloat16)
        cond_feat_buf = torch.zeros((1, bucket_len, cond_in_dim), device=device, dtype=torch.bfloat16)
        pair_feat_buf = torch.zeros(
            (1, bucket_len, bucket_len, pair_in_dim), device=device, dtype=torch.bfloat16
        )

        nsteps = task.num_steps
        ts = torch.linspace(0.0, 1.0, nsteps + 1, device=device, dtype=torch.float32)
        # Official RFD4 thinking_medium front-loaded schedule: 60 steps, 180 total trunk passes,
        # replaying the SAME 1 captured RFD4Trunk CUDA graph in a loop!
        if nsteps == 60:
            recycle_depths = [6] * 5 + [5] * 10 + [4] * 5 + [3] * 10 + [2] * 20 + [1] * 10
        else:
            recycle_depths = [3 if s < nsteps // 2 else 2 for s in range(nsteps)]

        # H100: the step's statements outside the trunk graph are two kernels (engine ``rfd4_step_glue`` step_pre / step_post)
        from foldjet.design.generation.driver import switched_off  # noqa: PLC0415

        fused_step = step_glue.serves_step(x_ca, x_ll, seq_feat_buf, cond_feat_buf, pair_feat_buf) and not switched_off("stepfuse")
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            for step in range(nsteps):
                if fused_step:
                    # H100: the time embedding, the packed feature columns and the pair distance features are ONE kernel (the
                    # buffers' other columns are zero from their creation and never written)
                    t_cat = step_glue.step_pre(ts, step, x_ca, x_ll, seq_feat_buf, cond_feat_buf, pair_feat_buf)
                else:
                    t_val = ts[step]
                    t_vec = t_val.expand(1, bucket_len)
                    t_emb = _sinusoidal_time_emb(t_vec, 256).to(torch.bfloat16)
                    t_cat = torch.cat([t_emb, t_emb], dim=-1)

                    # Pack sequence features [x_ca (3), x_ll (32), ...]
                    seq_feat_buf.zero_()
                    seq_feat_buf[:, :, :3] = x_ca.to(torch.bfloat16)
                    seq_feat_buf[:, :, 3:35] = x_ll.to(torch.bfloat16)

                    # Pack conditioning features [t_emb_ca (256), t_emb_ll (256), ...]
                    cond_feat_buf.zero_()
                    cond_feat_buf[:, :, :256] = t_emb
                    cond_feat_buf[:, :, 256:512] = t_emb

                    # Pack pair features [pair_dist_rbf (30), ...]
                    pair_feat_buf.zero_()
                    pair_feat_buf[:, :, :, :30] = _pair_dist_rbf(x_ca).to(torch.bfloat16)
                s_init = F.linear(seq_feat_buf, self.init_linear)
                c = F.linear(cond_feat_buf, self.cond_linear)
                c = self.trans_c2(self.trans_c1(c))
                pair_pre = F.linear(pair_feat_buf, self.pair_init_linear)
                p_cond = F.rms_norm(F.linear(t_cat, self.pair_cond_linear), (256,), self.pair_cond_ln, 1e-5)
                p_nc = F.rms_norm(p_cond, (256,), self.pair_adaln_nc, 1e-5)
                gamma = torch.sigmoid(F.linear(p_nc, self.pair_adaln_g_w, self.pair_adaln_g_b))
                beta = F.linear(p_nc, self.pair_adaln_b_w)
                n_rec = recycle_depths[step]
                # H100: the pair input is norm + modulation in one kernel written straight into the graph's buffer, and each recycle's
                # ``z_init + z_cycle(z)`` is one kernel into it as well (engine ``rfd4_step_glue``); elsewhere PyTorch's statements
                glue = (
                    step_glue.serves(pair_pre, self.pair_init_ln)
                    and step_glue.serves(trunk_graph.z_out, self.z_cycle.w_norm)
                    and tuple(pair_pre.shape) == tuple(trunk_graph.z_in.shape)
                )
                if glue:
                    z_init = step_glue.pair_init(pair_pre, self.pair_init_ln, gamma, beta, trunk_graph.z_in, state=n_rec > 1)
                else:
                    z_init = F.rms_norm(pair_pre, (384,), self.pair_init_ln, 1e-5)
                    z_init = (z_init * gamma[:, :, None, :] + beta[:, :, None, :]).contiguous()

                # Replay ONE single captured RFD4Trunk CUDA graph in a loop!
                s = z = None
                for cyc in range(n_rec):
                    z_in = None  # None: already in the graph's buffer (the glue wrote it)
                    if cyc == 0:
                        s_in = s_init
                        if not glue:
                            z_in = z_init
                    else:
                        assert s is not None and z is not None
                        s_in = s_init + self.s_cycle(s)
                        if glue:
                            y = F.linear(step_glue.recycle_norm(z, self.z_cycle.w_norm), self.z_cycle.w_lin)
                            step_glue.recycle_add(z_init, y, trunk_graph.z_in)
                        else:
                            z_in = (z_init + self.z_cycle(z)).contiguous()
                    s, z = trunk_graph.replay(s_in, z_in, c, mask)

                assert s is not None
                v_ca = self.ca_head(s)
                v_ll = self.ll_head(s)

                # Euler / SDE update on designed residues
                if fused_step and v_ca.dtype == torch.bfloat16 and v_ll.dtype == torch.bfloat16:
                    step_glue.step_post(ts, step, x_ca, x_ll, v_ca, v_ll, emit, binder_len)  # in place, one kernel
                else:
                    dt = ts[step + 1] - ts[step]
                    x_ca = x_ca + emit * (v_ca.float() * dt)
                    b_mean = (x_ca * emit).sum(dim=1, keepdim=True) / max(binder_len, 1)
                    x_ca = torch.where(emit > 0.5, x_ca - b_mean, x_ca)
                    x_ll = x_ll + emit * (v_ll.float() * dt)

            seq_logits = self.seq_head(s)[0, :real_len, :20].argmax(dim=-1)

        aa20 = "ARNDCQEGHILKMFPSTWYV"
        pred_seq = "".join(aa20[int(i)] for i in seq_logits.cpu().numpy())
        full_seq = (target_seq + pred_seq[t_len:]) if t_len > 0 else pred_seq
        coords_ang = (x_ca[0, :real_len].cpu().numpy() * 10.0).astype(np.float32)
        chain_ids = (["A"] * t_len + ["B"] * binder_len) if t_len > 0 else (["A"] * binder_len)
        res_idx = (
            np.concatenate([np.arange(1, t_len + 1), np.arange(1, binder_len + 1)])
            if t_len > 0
            else np.arange(1, binder_len + 1)
        )
        return GeneratedDesign(
            design_id=f"{task.name}_{design_idx}",
            coords_ca=coords_ang,
            sequence=full_seq,
            chain_ids=chain_ids,
            residue_indices=res_idx.astype(np.int32),
        )
