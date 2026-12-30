# Vendored OpenFold (AlphaFold2 / AlphaFold2-Multimer in PyTorch)

Everything under this directory is taken from **OpenFold**
(<https://github.com/aqlaboratory/openfold>), commit
`e938c184a291bf053af3b14c1e3e8bb29aee57e2` (2025-04-26, `main`), and is licensed under
the **Apache License 2.0**, as are the parts of it that derive from DeepMind's
AlphaFold. Each file keeps its upstream copyright header
(`Copyright 2021 AlQuraishi Laboratory` / `Copyright 2021 DeepMind Technologies Limited`).

FoldJet uses it for one thing: running AlphaFold2-Multimer forward and backward in
PyTorch, on the released AlphaFold-Multimer v3 parameters, so that binder hallucination
can use `torch.autograd` without JAX in the loop.

## What was taken

The inference subset only, file for file as upstream has it:

* `config.py`
* `model/`: `primitives`, `dropout`, `embedders`, `evoformer`, `msa`,
  `outer_product_mean`, `pair_transition`, `triangular_attention`,
  `triangular_multiplicative_update`, `template`, `structure_module`, `heads`, `model`
* `utils/`: `all_atom_multimer`, `checkpointing`, `chunk_utils`, `feats`,
  `import_weights`, `loss`, `precision_utils`, `rigid_utils`, `tensor_utils`,
  `geometry/`, `kernel/attention_core.py`
* `np/residue_constants.py`
* `data/data_transforms.py`, `data/data_transforms_multimer.py`

Not taken: the training loop, the data pipeline (MSA/template search), the relaxation
code, TorchScript helpers, and OpenFold's CUDA/Triton extensions.

## What was changed

Eleven edits, each marked in the source with a `FoldJet modification:` comment, plus the
mechanical import rewrite. Only one of them changes a number, and it is a gradient, not
a forward value: edit 6.

0. Every package-internal import was rewritten from `openfold.…` to
   `foldjet.models.design.models.af2._openfold.…` (mechanical, no behaviour change). `utils/feats.py`
   lost its unused `from openfold.np import protein`, which would have pulled in
   `modelcif`.
1. `utils/kernel/attention_core.py`: the `attn_core_inplace_cuda` extension import is
   optional (it is a CUDA extension this tree does not build).
2. `model/structure_module.py`: the same import is optional, and the IPA's in-place
   softmax branch is taken only when the extension is there. The branch is a memory
   optimisation; the plain softmax computes the same thing.
3. `model/evoformer.py`: `ExtraMSABlock`'s row attention asked for that extension by
   default (`use_memory_efficient_kernel=not (use_lma or use_deepspeed_evo_attention)`);
   it now asks for the plain path.
4. `model/primitives.py`: the `flash_attn` import is guarded by a `try`, because an
   installed `flash_attn` need not have the two submodules OpenFold imports. `use_flash`
   is never set here.
5. `model/model.py`: the multimer template embedder's intra-chain restriction is behind
   `globals.mask_template_interchain`, because ColabDesign and BindCraft run it without
   (ColabDesign's `rm_template_ic`, off by default). See
   `foldjet/design/models/af2/config.py`.
6. `model/structure_module.py`: the `rigids.stop_rot_gradient()` between structure-module
   layers is behind `globals.stop_rot_gradient`. AlphaFold cuts that gradient;
   ColabDesign deliberately does not (its `folding_multimer.py` line 467 and
   `folding.py` line 379 have the call commented out), and BindCraft descends the
   gradient that comes through. The forward is unchanged either way.
7. `utils/checkpointing.py` and `model/evoformer.py`: the activation-checkpoint calls
   pass `use_reentrant=False`, required since torch 2.4.
8. `model/model.py`, `model/embedders.py`, `model/template.py`, `utils/feats.py`: four
   constructions that built a tensor from a Python value on the HOST and copied it to
   the device on every forward -- `torch.tensor(num_recycles, device=...)`, two
   `new_tensor([inf])` bin edges and the `new_tensor(i)` template index -- are the same
   values filled on the device (`torch.full`, `new_full`). Identical numbers; a
   host-to-device copy inside `forward` is what makes a CUDA-graph capture of a design
   step refuse (`Cannot copy between CPU and CUDA tensors during CUDA graph capture`).
   `foldjet.models.design.models.af2.features.restype_atom_tables` is the same fix for the atom14/37
   tables, which `make_atom14_masks` rebuilt per call.
9. `utils/loss.py`: two device syncs in `compute_tm`, both on the ptm / iptm path that
   a design step reads every iteration. Python `max(torch.sum(...), 19)` calls
   `__bool__` on a CUDA tensor; `torch.clamp(..., min=19)` is the same number on the
   device. `(weighted == weighted.max()).nonzero()[0]` has a data-dependent output
   shape, so it can never be captured; `weighted.argmax()` selects the same (first)
   maximal index.
10. `utils/tensor_utils.py`, `utils/all_atom_multimer.py`: the last two host-to-device
   copies in a forward. `batched_gather` built its batch index with `torch.arange(s)`
   -- no device, so a CPU tensor used to index a CUDA one -- and now builds it on
   `data.device`; it also indexes with a tuple rather than a list, which is the same
   thing today and is deprecated in torch 2.9. `get_chi_atom_indices` and the
   chi-angle mask are cached per device with `lru_cache`, as `rigid_utils._get_quat`
   already was. Identical numbers.

`.ruff.toml` in this directory turns the repository's linting off for the vendored
files, so they stay as upstream wrote them and the next upstream diff stays readable.

`np/residue_constants.py` also reads `stereo_chemical_props.txt` from a `resources`
package; the file is not shipped (upstream downloads it) and is only used by the
violation loss, which this port does not run.
