"""Accumulated parameter gradients of N micro-batches, graphed vs eager, same batch and
same seeds (a training step's own connections).
python accequiv.py [--mb 3] [--atoms 1824] [--recycles 2]; runs on whatever foldjet is
on PYTHONPATH (old make_graphed_callables path or the new in-graph accumulation).
Reports, against the eager arm: loss, worst per-parameter relative rms / max error, and
the eager-vs-eager noise floor."""

import argparse
import collections
import contextlib
from pathlib import Path

import torch

from foldjet.design import boltzgen_train as bt
from foldjet.design.models import boltzgen
from foldjet.utils import seed as _seed

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/psk6950/bgtrain/smoke_data")
ap.add_argument("--atoms", type=int, default=1824)
ap.add_argument("--recycles", type=int, default=2)
ap.add_argument("--mb", type=int, default=3)
a = ap.parse_args()
out = Path("/home/psk6950/fj-w-bgt2-logs/equiv_out")
out.mkdir(parents=True, exist_ok=True)
_seed.seed_everything(0, deterministic=False)
cfg = bt.configure(
    "small",
    data=Path(a.data),
    out=out,
    seed=0,
    smoke=True,
    overrides=["trainer.accumulate_grad_batches=1", "data.num_workers=0"],
)
task = bt.instantiate(cfg)
model = task.model.cuda().train()
model.training_log = lambda *x, **k: None
model.log = lambda *x, **k: None
model.log_dict = lambda *x, **k: None
model.no_random_recycling_training = True
# zero-initialised weights make most downstream gradients exactly zero: perturb them so
# every gradient is a real signal
for p in model.parameters():
    if float(p.detach().abs().max()) == 0.0:
        p.data.normal_(0.0, 0.02)
model.training_args.recycling_steps = a.recycles
from boltzgen.task.train.data import TrainingDataModule

dm = TrainingDataModule(task.data)
dm.setup("fit")
it = iter(dm.train_dataloader())
pool = collections.defaultdict(list)
for _ in range(400):
    b = next(it)
    pool[tuple(b["atom_pad_mask"].shape)].append(b)
    if any(k[-1] == a.atoms and len(v) >= 1 for k, v in pool.items()):
        break
batch0 = dm.transfer_batch_to_device(
    [v for k, v in pool.items() if k[-1] == a.atoms][0][0], torch.device("cuda"), 0
)
NEW = hasattr(bt, "OwnedGrads")
owned = bt.OwnedGrads() if NEW else None
opt = torch.optim.SGD(model.parameters(), lr=0.0)


def reset():
    if NEW:
        for p in model.parameters():
            if p not in owned.buffers:
                p.grad = None
        owned.zero()
    else:
        # the old path's wrapper refills its buffers when installed; plain set_to_none
        # otherwise
        opt.zero_grad()


def one(tag):
    reset()
    losses = []
    for i in range(a.mb):
        _seed.seed_everything(123 + i, deterministic=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.training_step(dict(batch0), 0)
        loss.backward()
        boltzgen.sync_packed_gradients()
        losses.append(float(loss))
    torch.cuda.synchronize()
    if NEW and owned.buffers:
        owned.check()
    return losses, {
        n: p.grad.detach().double().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def cmp(tag, l1, g1, l0, ref):
    worst_rms = worst_max = 0.0
    wn = ""
    num = den = 0.0
    for n, g in g1.items():
        r = ref.get(n)
        if r is None or r.abs().max() == 0:
            continue
        e = g - r
        rms = float(e.pow(2).sum().sqrt() / r.pow(2).sum().sqrt())
        mx = float(e.abs().max() / r.abs().max())
        num += float(e.pow(2).sum())
        den += float(r.pow(2).sum())
        if rms > worst_rms:
            worst_rms, wn = rms, n
        worst_max = max(worst_max, mx)
    nonfinite = sum(int(not bool(torch.isfinite(g).all())) for g in g1.values())
    print(
        f"EQ {tag}: loss {sum(l1) / len(l1):.6f} ref {sum(l0) / len(l0):.6f} global "
        f"rel_rms {num**0.5 / max(den**0.5, 1e-30):.3e} worst per-param rel_rms "
        f"{worst_rms:.3e} ({wn}) worst rel_max {worst_max:.3e} params {len(g1)} "
        f"missing {len([n for n in ref if n not in g1])} extra "
        f"{len([n for n in g1 if n not in ref])} nonfinite {nonfinite}",
        flush=True,
    )


conns = [
    lambda m: boltzgen.connect_training(m, compute_dtype=None),
    lambda m: boltzgen.connect_losses(),
    lambda m: boltzgen.connect_msa(m),
    lambda m: boltzgen.connect_layernorms(m),
    lambda m: boltzgen.connect_miniformer(m),
    lambda m: boltzgen.connect_embedder(m),
    lambda m: boltzgen.connect_hoisted(m, graph=True),
    lambda m: boltzgen.connect_transitions(m),
    lambda m: boltzgen.connect_distance_encoder(m),
]
with contextlib.ExitStack() as st:
    for c in conns:
        st.enter_context(c(model))
    e0 = one("eager0")
    e2 = one("eager2")
    e3 = one("eager3")
    e1 = e2  # the first eager call differs (lazy state); e2 is the reference
    cmp("noise floor eager3 vs eager2", e3[0], e3[1], e2[0], e2[1])
    cmp("eager0 (first call) vs eager2", e0[0], e0[1], e2[0], e2[1])
    st.enter_context(bt.graph_recycles(model))
    if NEW:
        st.enter_context(bt.graph_trunk_grad(model, owned))
        runner = st.enter_context(bt.graph_structure(model, owned))
        owned.attach(opt)
    else:
        trunk = st.enter_context(bt.graph_trunk_grad(model))
        runner = st.enter_context(bt.graph_structure(model))
        params = list(model.structure_module.parameters())
        for r in trunk.values():
            params += list(r.module.parameters())
        bt.own_gradient_buffers(opt, params)
    seen = one("seen")
    cap = one("capture")
    cmp("graphed seen(eager first call) vs eager2", seen[0], seen[1], e1[0], e1[1])
    cmp("graphed capture-step vs eager2", cap[0], cap[1], e1[0], e1[1])
    for k in range(3):
        rep = one("replay")
        cmp(f"graphed replay{k} vs eager2", rep[0], rep[1], e1[0], e1[1])
    print(
        "EQ structure graph: captures",
        runner.captures,
        "replays",
        runner.replays,
        "eager",
        runner.fallbacks,
        "off",
        runner.off,
        flush=True,
    )
    miss = [n for n in e1[1] if n not in rep[1]]
    print(
        "EQ missing from the graphed arm (first 8):",
        miss[:8],
        "eager norms",
        [float(e1[1][n].norm()) for n in miss[:8]],
        flush=True,
    )
