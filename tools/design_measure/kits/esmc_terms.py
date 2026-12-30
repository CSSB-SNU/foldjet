"""Module-level harness of the two ESM-C terms of the ef2inv design step (195 tokens: PD-L1 115 + binder 80), real released weights, the step's own code:

* ``pair``: ``DeviceComplex.lm_pair`` (the tower + the pair shim over ``[BOS] target [EOS BOS] binder [EOS]``, forward, no grad);
* ``ppl``: ``ef2inv.pseudo_perplexity_gradient`` (4 masked copies of the binder through the masked LM, forward + input gradient).

``--mode prof``: eager torch-profiler kernel table (a few steps) + aten-op / stack attribution; ``--mode time``: CUDA-graph replay timing (events, N reps);
``--mode acc``: tensors of both terms saved / compared with ``--ref`` (an earlier ``--save``). config ``runtime.off = [...]`` switches as in the real step.
"""

from __future__ import annotations

import argparse
import collections
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

HOME = Path.home()
CK = HOME / ".cache/foldforge/checkpoints"
MODEL = CK / "esmfold2-fast/esmfold2_fast.miniworld.pt"
ESMC = HOME / "esmc-6b"
TARGET, BINDER = 115, 80


def build(device: torch.device):
    from foldjet.models.design.hallucination import ef2inv, ef2inv_device
    from foldjet.models.io import language
    from foldjet.models.io.language import _install_plan
    from foldjet.models.modules import language_model as lmod
    from foldjet.runtime.utils.seed import seed_all

    lm = lmod.load_esmc_masked_lm(str(ESMC), device=device, dtype=torch.bfloat16)
    cache: dict = {}
    cache["tower"] = _install_plan(
        lmod.load_esmc_sharing(lm, str(ESMC), device, torch.bfloat16), None, device
    )
    shim, tower = language.pair_components(
        "esmc", MODEL, device=device, dtype=torch.bfloat16, cache=cache, plan=None
    )
    seed_all(0)
    tgt = torch.randint(4, 24, (TARGET,)).to(device)
    stub = object.__new__(ef2inv_device.DeviceComplex)
    stub.__dict__.update(
        target_len=TARGET,
        binder_len=BINDER,
        lm=lmod,
        lm_prefix=torch.cat(
            [
                torch.tensor([lmod.BOS], device=device),
                tgt,
                torch.tensor([lmod.EOS, lmod.BOS], device=device),
            ]
        ),
        lm_suffix=torch.tensor([lmod.EOS], device=device),
        lm_positions=torch.cat(
            [torch.arange(1, TARGET + 1), torch.arange(TARGET + 3, TARGET + 3 + BINDER)]
        ).to(device),
        tokens=TARGET + BINDER + 4,
    )
    params = torch.randn(BINDER, 20).to(device).requires_grad_(True)
    loop = SimpleNamespace(sequence=lambda p, v: {"soft": torch.softmax(p, -1)})
    term = ef2inv.pseudo_perplexity_gradient(lm)
    index = torch.randint(0, 20, (BINDER,)).to(device)
    letters_ids = torch.randint(4, 24, (20,)).to(device)
    stub.binder_ids = letters_ids  # [20] table: index -> ESM-C id

    def pair_separate(idx):
        return ef2inv_device.DeviceComplex.lm_pair(
            stub, idx, tower=tower, shim=shim, dtype=torch.bfloat16
        )

    stub.pair_separate = pair_separate

    def pair():
        return ef2inv_device.DeviceComplex.lm_pair(
            stub, index, tower=tower, shim=shim, dtype=torch.bfloat16
        )

    def ppl():
        return term(loop, params, None)[0][1]

    stub.index = index
    stub.params, stub.loop, stub.shim = params, loop, shim

    def joint():
        # PROTOTYPE: the PPL batch plus the unmasked binder row (5 sequences) through the TOWER stack (fp32 norms), full autograd on all rows
        import math

        import torch.nn.functional as F

        design = torch.softmax(params, -1).unsqueeze(0)
        vocab = lm.config.vocab_size
        onehot = F.one_hot(design.argmax(-1), 20).to(design.dtype)
        st = (onehot - design).detach() + design
        ids = torch.zeros((1, BINDER + 2, vocab), dtype=torch.bfloat16, device=device)
        ids[:, 0, 0] = 1
        ids[:, -1, 2] = 1
        ids[:, 1:-1, 4:24] = st.to(torch.bfloat16)
        n_masked = max(1, math.ceil(0.15 * BINDER))
        drawn = torch.rand((4, BINDER), device=device)
        cols = drawn.topk(n_masked, dim=-1, largest=False).indices
        masked = torch.zeros((4, BINDER), dtype=torch.bool, device=device).scatter_(
            -1, cols, torch.ones_like(cols, dtype=torch.bool)
        )
        mask_token = (torch.arange(vocab, device=device) == 32).to(torch.bfloat16)
        copies = torch.where(
            F.pad(masked, (1, 1))[:, :, None], mask_token, ids.repeat(4, 1, 1)
        )
        batch = torch.cat([copies, ids.detach()], 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, *_ = tower.transformer(
                batch @ lm.esmc.embed.weight,
                sequence_id=None,
                layers_to_collect=[],
                output_attentions=False,
            )
            logits = lm.lm_head(hidden[:4])
        lp = logits.log_softmax(-1)[:, 1:-1, 4:24]
        nll = -(lp * design[0].to(lp.dtype).unsqueeze(0)).sum(-1)
        rows = torch.arange(4, device=device)[:, None]
        loss = nll[rows, cols.sort(dim=-1).values].reshape(-1).mean()
        return torch.autograd.grad(loss, params)[0], hidden[4]

    stub.joint = joint
    return pair, ppl, tower, lm, stub


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def timeit(graph, reps: int, inner: int = 10) -> list[float]:
    res = []
    for _ in range(reps):
        torch.cuda.synchronize()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(inner):
            graph.replay()
        b.record()
        torch.cuda.synchronize()
        res.append(a.elapsed_time(b) / inner)
    return res


def ref_hidden(tower, stub, device) -> None:
    """fp64 reference of the folding tower's hidden states (same weights, the module's math) against the module (fused or not, per ``runtime.off``): rms / max per layer."""
    import torch.nn.functional as F

    from foldjet.models.modules.esmc import modeling

    ids = torch.cat([stub.lm_prefix, stub.binder_ids[stub.index], stub.lm_suffix])[
        None
    ].to(torch.long)
    seq = (ids == stub.lm.BOS).cumsum(dim=1) - 1
    with torch.no_grad():
        out = tower(ids, sequence_id=seq, output_hidden_states=True)
        got = [h.double() for h in out.hidden_states]
        core = tower.transformer
        x = tower.embed(ids).double()
        b, s, d = x.shape
        mask = (seq.unsqueeze(-1) == seq.unsqueeze(-2)).unsqueeze(1)
        ref = []
        for i, block in enumerate(core.blocks):
            ref.append(x)
            at, ff = block.attn, block.ffn

            def ln(v, w, bb, eps):
                return F.layer_norm(
                    v, (d,), w.double(), None if bb is None else bb.double(), eps
                )

            qkv = (
                ln(
                    x,
                    at.layernorm_qkv.layer_norm_weight,
                    at.layernorm_qkv.layer_norm_bias,
                    at.layernorm_qkv.eps,
                )
                @ at.layernorm_qkv.weight.double().T
            )
            q, k, v = qkv.chunk(3, dim=-1)
            q = ln(q, at.q_ln.weight, None, at.q_ln.eps)
            k = ln(k, at.k_ln.weight, None, at.k_ln.eps)
            dh = at.d_head
            t = torch.arange(s, device=device, dtype=torch.float64)
            freqs = torch.outer(t, at.rotary._compute_inv_freq(device).double())
            cos, sin = freqs.cos()[None, :, None], freqs.sin()[None, :, None]

            def rope(z):
                z = z.view(b, s, at.n_heads, dh)
                z1, z2 = z[..., : dh // 2], z[..., dh // 2 :]
                return torch.cat([z1 * cos - z2 * sin, z2 * cos + z1 * sin], -1)

            q4, k4 = rope(q).transpose(1, 2), rope(k).transpose(1, 2)
            v4 = v.view(b, s, at.n_heads, dh).transpose(1, 2)
            ctx = (
                F.scaled_dot_product_attention(q4, k4, v4, mask)
                .transpose(1, 2)
                .reshape(b, s, d)
            )
            x = x + (ctx @ at.out_proj.weight.double().T) / block.scaling_factor
            h = (
                ln(x, ff.layer_norm_weight, ff.layer_norm_bias, ff.eps)
                @ ff.fc1_weight.double().T
            )
            h1, h2 = h.chunk(2, dim=-1)
            x = (
                x
                + ((F.silu(h1) * h2) @ ff.fc2_weight.double().T) / block.scaling_factor
            )
        ref.append(
            F.layer_norm(x, (d,), core.norm.weight.double(), None, core.norm.eps)
        )
    print(
        "REF fused-tower flag:",
        modeling.FUSED_FOLD_TOWER,
        "n_hidden",
        len(got),
        len(ref),
        flush=True,
    )
    for i in (0, 1, 10, 20, 40, 60, 78, 79, 80):
        e = (got[i] - ref[i]).abs()
        print(
            f"REF layer {i:2d}: rms_err={e.pow(2).mean().sqrt().item():.4e} max_err={e.max().item():.4e} ref_rms={ref[i].pow(2).mean().sqrt().item():.4e} ref_max={ref[i].abs().max().item():.4e}",
            flush=True,
        )


def ppl_diag(tower, lm, stub, device) -> None:
    """The PPL term on a natural sequence (ubiquitin) with the identity mapping (design columns taken as ESM-C ids 4..23: the old code) and the permutation;
    then the gradient of the bf16 term against fp32 and fp64 evaluations of the same weights and masks."""
    import copy

    from foldjet.models.design.hallucination import ef2inv
    from foldjet.models.design.hallucination.spec import AA_ALPHABET
    from foldjet.runtime.utils.seed import seed_all

    seq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    cols = torch.tensor([AA_ALPHABET.index(c) for c in seq], device=device)
    params = (torch.nn.functional.one_hot(cols, 20).float() * 6.0).requires_grad_()
    loop = SimpleNamespace(sequence=lambda p, v: {"soft": torch.softmax(p, -1)})
    term = ef2inv.pseudo_perplexity_gradient(lm)
    real = ef2inv.design_to_lm_matrix

    def lm_loss(model_stack, head, dtype):
        seed_all(11)
        design, copies, rows, cols_ = term.inputs(loop, params, None)
        if dtype == torch.bfloat16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model_stack.transformer(
                    copies @ lm.esmc.embed.weight.to(copies.dtype),
                    sequence_id=None,
                    layers_to_collect=[],
                    output_attentions=False,
                )[0]
                logits = head(hidden)
        else:
            hidden = model_stack.transformer(
                copies.to(dtype) @ lm.esmc.embed.weight.to(dtype),
                sequence_id=None,
                layers_to_collect=[],
                output_attentions=False,
            )[0]
            logits = head(hidden)
        return term.loss_of(design, logits, rows, cols_)

    for name, fn in (
        ("identity (old)", lambda dev: torch.eye(20, device=dev)),
        ("permutation (cookbook)", real),
    ):
        ef2inv.design_to_lm_matrix = fn
        with torch.no_grad():
            print(
                f"PPLDIAG ubiquitin masked-NLL, {name}: {lm_loss(lm.esmc, lm.lm_head, torch.bfloat16).item():.4f}",
                flush=True,
            )
    ef2inv.design_to_lm_matrix = real
    seed_all(11)
    g_bf = term(loop, params, None)[0][1].detach().double()
    for label, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        stack = copy.deepcopy(lm.esmc).to(dt)
        head = copy.deepcopy(lm.lm_head).to(dt)
        loss = lm_loss(stack, head, dt)
        ref = torch.autograd.grad(loss, params)[0].detach().double()
        d = g_bf - ref
        print(
            f"PPLDIAG {label}: loss={loss.item():.4f} ref_rms={ref.pow(2).mean().sqrt().item():.3e} bf16-vs-ref rms_err={d.pow(2).mean().sqrt().item():.3e} rel={d.pow(2).mean().sqrt().item() / ref.pow(2).mean().sqrt().item():.3f} cos={torch.nn.functional.cosine_similarity(g_bf.flatten(), ref.flatten(), dim=0).item():.4f}",
            flush=True,
        )
        del stack, head
        torch.cuda.empty_cache()
        if label == "fp64":
            term2 = ef2inv.pseudo_perplexity_gradient(lm)
            term2.attach(tower, stub, stub.shim)
            seed_all(11)
            term2.prepare(loop, params, None)
            term2.take_pair(torch.bfloat16)
            g_joint = term2(loop, params, None)[0][1].detach().double()
            d = g_joint - ref
            print(
                f"PPLDIAG joint tower-fp32-norm route vs fp64: rel={d.pow(2).mean().sqrt().item() / ref.pow(2).mean().sqrt().item():.3f} cos={torch.nn.functional.cosine_similarity(g_joint.flatten(), ref.flatten(), dim=0).item():.4f}",
                flush=True,
            )


def flag_target(spec: str):
    import importlib

    mod, _, name = spec.rpartition(":")
    return importlib.import_module(mod or "foldjet.models.modules.esmc.modeling"), name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        default="time",
        choices=[
            "prof",
            "time",
            "acc",
            "ab",
            "cmp",
            "ref",
            "jointcheck",
            "gradref",
            "ppldiag",
        ],
    )
    ap.add_argument("--terms", default="pair,ppl")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--save", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument(
        "--flag",
        default="FUSED_FOLD_TOWER",
        help="ab / cmp: a boolean switch (MODULE:NAME, default module foldjet.models.modules.esmc.modeling), True = new",
    )
    ap.add_argument(
        "--sdpa",
        default="",
        help="flash | efficient | cudnn: restrict F.scaled_dot_product_attention to that backend",
    )
    ap.add_argument("--stack", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda")
    from foldjet.runtime.utils.seed import seed_all

    pair, ppl, tower, lm, stub = build(device)
    from foldjet.models.design.hallucination import ef2inv as _ef2inv

    jterm = _ef2inv.pseudo_perplexity_gradient(lm)
    jterm.attach(tower, stub, stub.shim)

    def joint_real():
        jterm.prepare(stub.loop, stub.params, None)
        pair_ = jterm.take_pair(torch.bfloat16)
        return jterm(stub.loop, stub.params, None)[0][1], pair_

    fns = {
        "pair": pair,
        "ppl": ppl,
        "joint": lambda: stub.joint()[0],
        "jointreal": lambda: joint_real()[0],
    }
    if a.sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backend = {
            "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "cudnn": SDPBackend.CUDNN_ATTENTION,
        }[a.sdpa]

        def restricted(fn):
            def run():
                with sdpa_kernel([backend]):
                    return fn()

            return run

        fns = {k: restricted(v) for k, v in fns.items()}
    terms = a.terms.replace("+", ",").split(",")
    from foldjet.config import get_config

    print("OFF", ",".join(get_config().runtime.off), flush=True)
    if a.mode == "time":
        for t in terms:
            g, _ = capture(fns[t])
            ms = timeit(g, a.reps)
            body = ms[2:] if len(ms) > 3 else ms
            print(
                f"TIME {t} median={statistics.median(body):.3f} ms  min={min(body):.3f} max={max(body):.3f} all={[round(x, 3) for x in ms]}",
                flush=True,
            )
    elif a.mode == "acc":
        outs = {}
        for t in terms:
            seed_all(1234)
            outs[t] = fns[t]().detach().float().cpu()
            print(
                f"ACC {t} shape={tuple(outs[t].shape)} sum={outs[t].double().sum().item():.6f}",
                flush=True,
            )
        if a.save:
            torch.save(outs, a.save)
        if a.ref:
            ref = torch.load(a.ref)
            for t in terms:
                d = (outs[t] - ref[t]).abs()
                print(
                    f"CMP {t} max_abs={d.max().item():.3e} rms={d.pow(2).mean().sqrt().item():.3e} ref_rms={ref[t].pow(2).mean().sqrt().item():.3e} equal={bool(torch.equal(outs[t], ref[t]))}",
                    flush=True,
                )
    elif a.mode == "ab":
        modeling, flag = flag_target(a.flag)
        graphs = {}
        keep: list = []
        for t in terms:
            for state in (True, False):
                setattr(modeling, flag, state)
                keep.append(
                    stub.__dict__.pop("_lm_x", None)
                )  # a captured graph keeps writing into it
                graphs[t, state] = capture(fns[t])[0]
        for t in terms:
            res = {True: [], False: []}
            for _ in range(a.reps):
                for state in (False, True):
                    res[state] += timeit(graphs[t, state], 1, inner=20)
            body = {s: v[2:] for s, v in res.items()}
            old, new = statistics.median(body[False]), statistics.median(body[True])
            print(
                f"AB {a.flag} {t}: old={old:.3f} [{min(body[False]):.3f}..{max(body[False]):.3f}] new={new:.3f} [{min(body[True]):.3f}..{max(body[True]):.3f}] ms  ratio={old / new:.3f}x",
                flush=True,
            )
    elif a.mode == "cmp":
        modeling, flag = flag_target(a.flag)
        for t in terms:
            outs = {}
            for state in (False, True):
                setattr(modeling, flag, state)
                stub.__dict__.pop("_lm_x", None)
                seed_all(1234)
                outs[state] = fns[t]().detach().double()
            d = (outs[True] - outs[False]).abs()
            print(
                f"CMP {a.flag} {t} new-vs-old: max_abs={d.max().item():.3e} rms={d.pow(2).mean().sqrt().item():.3e} ref_rms={outs[False].pow(2).mean().sqrt().item():.3e} equal={bool(torch.equal(outs[True], outs[False]))}",
                flush=True,
            )
    elif a.mode == "jointcheck":
        from foldjet.models.design.hallucination import ef2inv

        term = ef2inv.pseudo_perplexity_gradient(lm)
        seed_all(7)
        g_old = term(stub.loop, stub.params, None)[0][1].detach().double()
        term.attach(tower, stub, stub.shim)
        seed_all(7)
        term.prepare(stub.loop, stub.params, None)
        pair_new = term.take_pair(torch.bfloat16).detach().double()
        g_new = term(stub.loop, stub.params, None)[0][1].detach().double()
        idx = torch.softmax(stub.params, -1).argmax(-1).detach()
        (
            stub.lm_pair_with(idx).detach().double()
            if hasattr(stub, "lm_pair_with")
            else None
        )

        def rel(x, y):
            d = x - y
            return f"rms={d.pow(2).mean().sqrt().item():.3e} max={d.abs().max().item():.3e} ref_rms={y.pow(2).mean().sqrt().item():.3e} ref_max={y.abs().max().item():.3e}"

        print("JOINT grad new-vs-old", rel(g_new, g_old), flush=True)
        print(
            "JOINT pair new-vs-separate",
            rel(pair_new, stub.pair_separate(idx).double()),
            flush=True,
        )
    elif a.mode == "gradref":
        import copy

        from foldjet.models.design.hallucination import ef2inv

        term = ef2inv.pseudo_perplexity_gradient(lm)
        grads = {}
        seed_all(7)
        grads["old (LM bf16 norms)"] = (
            term(stub.loop, stub.params, None)[0][1].detach().double()
        )
        term.attach(tower, stub, stub.shim)
        for name, off in (
            ("new (tower fp32 norms, prefix)", True),
            ("new, no prefix", False),
        ):
            ef2inv.PREFIX_GRAD = off
            seed_all(7)
            term.prepare(stub.loop, stub.params, None)
            term.take_pair(torch.bfloat16)
            grads[name] = term(stub.loop, stub.params, None)[0][1].detach().double()
        seed_all(7)
        design, copies, rows, cols = term.inputs(stub.loop, stub.params, None)
        tower32 = copy.deepcopy(tower).float()
        head32 = copy.deepcopy(lm.lm_head).float()
        hidden = tower32.transformer(
            copies.float() @ lm.esmc.embed.weight.float(),
            sequence_id=None,
            layers_to_collect=[],
            output_attentions=False,
        )[0]
        loss = term.loss_of(design, head32(hidden), rows, cols)
        ref = torch.autograd.grad(loss, stub.params)[0].detach().double()
        print(
            f"GRADREF ref_rms={ref.pow(2).mean().sqrt().item():.3e} ref_max={ref.abs().max().item():.3e}",
            flush=True,
        )
        for name, g in grads.items():
            d = g - ref
            print(
                f"GRADREF {name}: rms_err={d.pow(2).mean().sqrt().item():.3e} rel={d.pow(2).mean().sqrt().item() / ref.pow(2).mean().sqrt().item():.3f} max_err={d.abs().max().item():.3e}",
                flush=True,
            )
    elif a.mode == "ppldiag":
        ppl_diag(tower, lm, stub, device)
    elif a.mode == "ref":
        ref_hidden(tower, stub, device)
    else:
        from torch.profiler import ProfilerActivity, profile

        for t in terms:
            for _ in range(2):
                fns[t]()
            torch.cuda.synchronize()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                with_stack=bool(a.stack),
            ) as prof:
                for _ in range(a.steps):
                    fns[t]()
                torch.cuda.synchronize()
            ev = [
                e
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            fam: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
            for e in ev:
                f = fam[e.name[:100]]
                f[0] += 1
                f[1] += e.device_time_total
            tot = sum(v[1] for v in fam.values()) / a.steps / 1e3
            print(
                f"PROF {t}: kernel time {tot:.3f} ms/step, launches/step {sum(v[0] for v in fam.values()) / a.steps:.0f}",
                flush=True,
            )
            for k, v in sorted(fam.items(), key=lambda kv: -kv[1][1])[:45]:
                print(
                    f"PK {t} {v[1] / a.steps / 1e3:8.3f} ms  n/step={v[0] / a.steps:7.1f}  avg={v[1] / v[0]:8.1f} us  {k}",
                    flush=True,
                )
            if a.stack:
                path = (
                    Path.home() / "kw-e3esmc" / "work" / f"stacks_{t}_{os.getpid()}.txt"
                )
                prof.export_stacks(str(path), "self_cuda_time_total")
                by_src: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
                for line in path.read_text().splitlines():
                    frames, _, value = line.rpartition(" ")
                    parts = frames.split(";")
                    if not value.isdigit() or int(value) <= 0:
                        continue
                    mine = [
                        p
                        for p in parts
                        if "foldjet" in p
                        and "esmc_terms" not in p
                        and "site-packages" not in p
                    ]
                    key = (
                        (mine[-1] if mine else "?").replace(str(Path.home()), "~")[
                            -110:
                        ]
                        + "  <"
                        + parts[-1][:30]
                        + ">"
                    )
                    by_src[key][0] += 1
                    by_src[key][1] += int(value)
                print(
                    f"PROFSRC {t}: self CUDA time (us/step) by the innermost foldjet source line",
                    flush=True,
                )
                for k, v in sorted(by_src.items(), key=lambda kv: -kv[1][1])[:40]:
                    print(f"PS {t} {v[1] / a.steps / 1e3:8.3f} ms  {k}", flush=True)
                continue
            ka = prof.key_averages()
            ops = sorted(
                [k for k in ka if k.device_type == torch.autograd.DeviceType.CPU],
                key=lambda k: (
                    -k.self_device_time_total
                    if hasattr(k, "self_cuda_time_total")
                    else 0
                ),
            )
            print(f"PROFOPS {t} (aten ops by CUDA time launched, per step)", flush=True)
            for k in ops[:30]:
                dt = getattr(k, "device_time_total", 0)
                print(
                    f"PO {t} {dt / a.steps / 1e3:8.3f} ms  n/step={k.count / a.steps:7.1f}  {k.key[:70]}  {'|'.join(k.stack[:5]) if a.stack and k.stack else ''}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
