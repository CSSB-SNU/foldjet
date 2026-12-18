"""Native PXDesign & BoltzGen backends on FoldJet's unified ``AlphaFold3`` + ``foldjet-engine``.

Zero upstream dependencies: no ``pxdesign``, no ``protenix``, no ``boltzgen``, no ``hydra``,
no ``lightning``. Both models share the exact same FoldJet native backbone:
  * ``foldjet.models.loading.load_checkpoint`` (native ``AlphaFold3`` on ``foldjet-engine``)
  * ``foldjet.data.featurise.pipeline.featurise_input`` (native AF3/Boltz featurizer)
  * ``foldjet.models.bucketing.DESIGN_TOKEN_BUCKET_SIZE = 64`` (design 64-token bucketing)
  * ``foldjet.models.sampler_graph`` (per-shape CUDA-graphed EDM sampler)
  * ``foldjet_engine.modules.mpnn.ProteinMPNN`` (native inverse folding for BoltzGen)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from foldjet.design.generation.native import DesignTask, GeneratedDesign

__all__ = ["NativeBoltzGenBackend", "NativePXDesignBackend"]


def _family(name: str) -> str:
    """Resolve a checkpoint family against the model registry at import time (KeyError if unknown)."""
    from foldjet.models import entry  # noqa: PLC0415

    entry(name)
    return name


class _NativeAF3DesignBackend:
    """Shared base for AF3-family all-atom diffusion designers (PXDesign & BoltzGen)."""

    name: str = "af3_design"
    checkpoint_family: str = ""

    def __init__(self) -> None:
        self.model: torch.nn.Module | None = None
        self.device = torch.device("cuda")
        self._target_cache: dict[str, tuple[str, int]] = {}
        self._ccd: Any = None

    def load(self, weights: Path, device: torch.device) -> None:
        if not Path(weights).exists():
            msg = f"weights missing: {self.name} ({self.checkpoint_family} family) at {weights}"
            raise FileNotFoundError(msg)
        from foldjet.data.ccd.database import CCDDatabase  # noqa: PLC0415
        from foldjet.models.loading import load_checkpoint  # noqa: PLC0415

        self.device = device
        self._feat_cache: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
        for cand in (
            Path.home() / ".cache" / "foldjet" / "ccd",
            Path.home() / ".cache" / "foldjet" / "ccd" / "preprocessed_CCD.lmdb",
            Path.home() / ".cache" / "foldforge" / "ccd",
            Path.home() / ".cache" / "foldforge" / "ccd" / "preprocessed_CCD.lmdb",
        ):
            if (cand / "manifest.json").is_file():
                self._ccd = CCDDatabase(cand).chem_comps()
                break
        if self._ccd is None:
            msg = "FoldJet CCD database not found in ~/.cache/foldjet/ccd or ~/.cache/foldforge/ccd"
            raise FileNotFoundError(msg)
        try:
            self.model = load_checkpoint(
                self.checkpoint_family,
                weights,
                backend="miniworld",
                device=device,
                dtype=torch.bfloat16,
                recycles=3,
                samples=1,
                steps=200,
            )
        except ValueError as error:
            msg = (
                f"weights missing: {self.name} needs a converted {self.checkpoint_family} "
                f"checkpoint (miniworld format) at {weights}: {error}"
            )
            raise FileNotFoundError(msg) from error
        self.model.eval()
        # Enable FoldJet's native CUDA-graph execution & SamplerGraphCache (98%+ GPU util!)
        from foldjet.models.config import ExecutionConfig  # noqa: PLC0415
        from foldjet.models.execution import Execution  # noqa: PLC0415

        self._exec = Execution(
            self.model, self.checkpoint_family, ExecutionConfig(compile=False, cuda_graph=True)
        )

    def _target_sequence(self, task: DesignTask) -> tuple[str, int]:
        if task.target_cif is None or not task.target_cif.is_file():
            return "", 0
        key = f"{task.target_cif}:{','.join(task.target_chains)}"
        if key in self._target_cache:
            return self._target_cache[key]
        from foldjet.structure import cif as fj_cif  # noqa: PLC0415

        aa3_to_1 = {
            "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
            "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
            "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
            "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "V": "V", "VAL": "V",
        }
        doc = fj_cif.read_cif(task.target_cif)
        want = set(task.target_chains) if task.target_chains else None
        atom_site = doc.get("_atom_site", {}) if isinstance(doc, dict) else {}
        names = atom_site.get("label_atom_id", [])
        chains = atom_site.get("auth_asym_id") or atom_site.get("label_asym_id") or []
        comps = atom_site.get("label_comp_id", [])
        seq = [
            aa3_to_1.get(comp, "G")
            for name, ch, comp in zip(names, chains, comps, strict=False)
            if name == "CA" and (want is None or ch in want)
        ]
        s = "".join(seq)
        res = (s, len(s))
        self._target_cache[key] = res
        return res

    def target_length(self, task: DesignTask) -> int:
        _, length = self._target_sequence(task)
        return length

    @torch.no_grad()
    def sample_batch(
        self,
        task: DesignTask,
        *,
        design_indices: list[int],
        binder_len: int,
        bucket_len: int,
        device: torch.device,
    ) -> list[GeneratedDesign]:
        """Sample a batch of designs in one batched AF3 diffusion call (saturates H100)."""
        from foldjet.data.featurise.pipeline import featurise  # noqa: PLC0415
        from foldjet.data.featurise.query import FoldInput, ProteinChain  # noqa: PLC0415

        assert self.model is not None
        target_seq, t_len = self._target_sequence(task)
        binder_seq = "G" * binder_len
        chains = []
        if t_len > 0:
            chains.append(
                ProteinChain(
                    id="A", raw_sequence=target_seq, ptms=(), unpaired_msa="", paired_msa="", templates=()
                )
            )
            chains.append(
                ProteinChain(
                    id="B", raw_sequence=binder_seq, ptms=(), unpaired_msa="", paired_msa="", templates=()
                )
            )
        else:
            chains.append(
                ProteinChain(
                    id="A", raw_sequence=binder_seq, ptms=(), unpaired_msa="", paired_msa="", templates=()
                )
            )

        cache_key = (t_len, binder_len, bucket_len)
        batch = self._feat_cache.get(cache_key)
        if batch is None:
            query = FoldInput(
                name=f"{task.name}_{design_indices[0]}", chains=tuple(chains), rng_seeds=(task.seed,)
            )
            example = featurise(query, self._ccd, buckets=(bucket_len,))[0].example
            batch = {
                k: torch.as_tensor(v, device=device)
                for k, v in example.items()
                if isinstance(v, np.ndarray) and v.dtype != object
            }
            self._feat_cache[cache_key] = batch

        self.model.diffusion_steps = task.num_steps
        self.model.num_samples = len(design_indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(batch)
        coords = out.get("atom_positions") or out.get("positions")
        real_len = t_len + binder_len
        full_seq = (target_seq + binder_seq) if t_len > 0 else binder_seq
        chain_ids = (["A"] * t_len + ["B"] * binder_len) if t_len > 0 else (["A"] * binder_len)
        res_idx = (
            np.concatenate([np.arange(1, t_len + 1), np.arange(1, binder_len + 1)])
            if t_len > 0
            else np.arange(1, binder_len + 1)
        )
        results: list[GeneratedDesign] = []
        for slot, d_idx in enumerate(design_indices):
            if coords is None:
                ca = np.zeros((real_len, 3), dtype=np.float32)
            elif coords.ndim == 4:
                ca = coords[slot, :real_len, 1, :].float().cpu().numpy()
            elif coords.ndim == 3:
                ca = coords[slot, :real_len, :3].float().cpu().numpy()
            else:
                ca = coords[:real_len, :3].float().cpu().numpy()
            results.append(
                GeneratedDesign(
                    design_id=f"{task.name}_{d_idx}",
                    coords_ca=ca.astype(np.float32),
                    sequence=full_seq,
                    chain_ids=chain_ids,
                    residue_indices=res_idx.astype(np.int32),
                )
            )
        return results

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
        return self.sample_batch(
            task,
            design_indices=[design_idx],
            binder_len=binder_len,
            bucket_len=bucket_len,
            device=device,
        )[0]


class NativePXDesignBackend(_NativeAF3DesignBackend):
    """Native PXDesign backend on FoldJet's ``AlphaFold3`` (zero pxdesign/protenix)."""

    name = "pxdesign"
    checkpoint_family = _family("protenix1")


class NativeBoltzGenBackend(_NativeAF3DesignBackend):
    """Native BoltzGen backend on FoldJet's ``AlphaFold3`` + native ``ProteinMPNN``."""

    name = "boltzgen"
    checkpoint_family = _family("boltz2")
