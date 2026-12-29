"""Reference helpers for a PRIVATE JAX environment (code only): import upstream's model
with ``alphafold3`` stubbed out (the model math never uses it).

Not part of FoldJet's runtime, which imports none of this. Set ``APN_UPSTREAM`` to the
upstream checkout."""

import importlib.abc
import importlib.machinery
import sys
import types  # noqa: F401 - re-exported to the drivers by `from common import *`
from unittest import mock


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "alphafold3" or name.startswith("alphafold3."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = mock.MagicMock(name=spec.name)
        m.__path__ = []
        m.__spec__ = spec
        m.__name__ = spec.name
        m.__loader__ = self
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Stub())
import os

sys.path.insert(
    0, os.path.join(os.environ["APN_UPSTREAM"], "src")
)  # a clone of google-deepmind/alphaprotein-novo (code only)
import jax  # noqa: F401 - same
import jax.numpy as jnp
import numpy as np
from alphaprotein_novo.model import config as C  # noqa: F401 - same
from alphaprotein_novo.model import denoiser as D  # noqa: F401 - same
from alphaprotein_novo.model import sampling as S  # noqa: F401 - same
from alphaprotein_novo.model import types as T


def make_inputs(L=100, K=8, seed=0, A=37, num_tokens=65):
    r = np.random.RandomState(seed)
    mask = np.zeros((L, A), np.int32)
    mask[:, :5] = 1
    sc = r.rand(L, A) < 0.3
    mask = np.maximum(mask, (sc & (np.arange(A) >= 5)).astype(np.int32))
    mask[L - 3 :, :] = 0
    mask[L - 3 :, 0] = 1  # ligand-ish rows
    is_lig = np.zeros(L, np.int32)
    is_lig[L - 3 :] = 1
    pos = (r.randn(L, A, 3) * 8).astype(np.float32) * mask[..., None]
    aatype = r.randint(0, 20, L).astype(np.int32)
    aatype[L - 3 :] = 21 + r.randint(0, 43, 3)
    chain = np.zeros(L, np.int32)
    chain[L - 3 :] = 1
    resi = np.arange(L, dtype=np.int32)
    resi[40:] += 3
    seqmask = np.ones(L, np.int32)
    prot = T.Protein(
        aatype=jnp.array(aatype),
        atom_mask=jnp.array(mask),
        atom_positions=jnp.array(pos),
        chain_index=jnp.array(chain),
        residue_index=jnp.array(resi),
        sequence_mask=jnp.array(seqmask),
        is_ligand_mask=jnp.array(is_lig),
    )
    fixed_atom = np.zeros((L, A), np.int32)
    fixed_atom[10:18] = mask[10:18]
    fixed_atom[L - 3 :] = mask[L - 3 :]
    fixed_seq = fixed_atom.any(-1).astype(np.int32)
    upos = (r.randn(K, A, 3) * 6).astype(np.float32)
    umask = np.zeros((K, A), np.int32)
    umask[:, :4] = 1
    umask[K - 2 :] = 0  # last two keys padding
    upos *= umask[..., None]
    d = T.DiffusionInput(
        protein=prot,
        fixed_atom_mask=jnp.array(fixed_atom),
        fixed_seq_mask=jnp.array(fixed_seq),
        t_struct=jnp.float32(3.7),
        t_seq=jnp.float32(3.7),
        self_cond_atom_positions=jnp.array(
            (r.randn(L, A, 3) * 5).astype(np.float32) * mask[..., None]
        ),
        self_cond_aatype=jnp.zeros((L, num_tokens), jnp.float32),
        crop_cond_atom_positions=jnp.array(pos * fixed_atom[..., None]),
        crop_cond_aatype=jnp.array(aatype * fixed_seq),
        unindexed_motif_atom_positions=jnp.array(upos),
        unindexed_motif_atom_mask=jnp.array(umask),
        unindexed_motif_aatype=jnp.array(r.randint(0, 20, K).astype(np.int32)),
        unindexed_motif_aatype_mask=jnp.array((np.arange(K) < K - 2).astype(np.int32)),
        unindexed_motif_orig_res_id=jnp.array(np.arange(K, dtype=np.int32) * 2),
        unindexed_motif_orig_chain_index=jnp.zeros(K, jnp.int32),
        ligand_charge=jnp.array(
            np.where(is_lig, r.randint(-1, 2, L), 0).astype(np.float32)
        ),
        ligand_hybridization=jnp.array(
            np.where(is_lig, r.randint(0, 8, L), -1).astype(np.int32)
        ),
    )
    return d


def flatten(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + k + "/"))
        else:
            out[prefix + k] = np.asarray(v)
    return out


def randomise(params, seed=1):
    r = np.random.RandomState(seed)
    flat = flatten(params)
    new = {}
    for k, v in flat.items():
        name = k.rsplit("/", 1)[1]
        if name == "weights":
            a = r.randn(*v.shape) / np.sqrt(
                np.prod(v.shape[:-1]) if len(v.shape) > 1 else v.shape[0]
            )
        elif name == "scale":
            a = 1 + 0.1 * r.randn(*v.shape)
        else:
            a = 0.1 * r.randn(*v.shape)
        new[k] = a.astype(np.float32)
    return new


def unflatten(flat):
    t = {}
    for k, v in flat.items():
        cur = t
        parts = k.split("/")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = jnp.array(v)
    return t


def real_params(directory):
    """The user's own copy of the generator parameters (``APN_WEIGHTS`` = the directory
    holding ``generator.bin.zst``), read with upstream's reader, as ``{scope/name:
    fp32}``.
    Keep the result private: the parameter terms forbid sharing the weights."""
    from alphaprotein_novo.model import params as up

    flat = flatten(up.get_model_haiku_params(directory))
    return {(k.removeprefix("params/")): v.astype(np.float32) for k, v in flat.items()}
