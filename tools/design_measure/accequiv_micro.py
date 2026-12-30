"""Whole-micro-batch graph (forward + loss + backward + accumulation in ONE graph) vs
eager: accumulated parameter gradients of N micro-batches,
same batch and same seeds, the same connections as a training step. Also: replays are
not frozen (consecutive replays without reseeding give different
losses), the graphed stream equals the eager stream under one seed (grad agreement), and
the graph follows weight changes (an in-place weight update
between replays, compared with eager on the new weights).
python accequiv_micro.py [--mb 3] [--atoms 1824] [--recycles 2]"""

import argparse
import collections
import contextlib
from pathlib import Path

import torch
from foldjet_engine.kernels import _capture

from foldjet.models.design import boltzgen_train as bt
from foldjet.models.design.models import boltzgen
from foldjet.models.design.models.boltzgen import micrograph
from foldjet.runtime.utils import seed as _seed

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/psk6950/bgtrain/smoke_data")
ap.add_argument("--atoms", type=int, default=1824)
ap.add_argument("--recycles", type=int, default=2)
ap.add_argument("--mb", type=int, default=3)
ap.add_argument("--private", type=int, default=0)
a = ap.parse_args()
out = Path("/home/psk6950/fj-w-bgt3-logs/equiv_out")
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
owned = bt.OwnedGrads()
opt = torch.optim.SGD(model.parameters(), lr=0.0)


def reset():
    for p in model.parameters():
        if p not in owned.buffers:
            p.grad = None
    owned.zero()


def one(tag, reseed=True):
    reset()
    losses = []
    for i in range(a.mb):
        if reseed:
            _seed.seed_everything(123 + i, deterministic=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.training_step(dict(batch0), 0)
        loss.backward()
        boltzgen.sync_packed_gradients()
        losses.append(float(loss))
    torch.cuda.synchronize()
    if owned.buffers:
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
    return num**0.5 / max(den**0.5, 1e-30)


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
    lambda m: __import__(
        "foldjet.models.design.models.boltzgen.syncfree", fromlist=["x"]
    ).syncfree_training(),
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
    owned.attach(opt)
    runner = st.enter_context(
        micrograph.graph_microbatch(
            model, owned, accumulate=1, shared_pool=not a.private
        )
    )
    seen = one("seen")
    cap = one("capture")
    cmp("micro seen(eager first calls) vs eager2", seen[0], seen[1], e1[0], e1[1])
    cmp("micro capture-step vs eager2", cap[0], cap[1], e1[0], e1[1])
    worst = 0.0
    for k in range(3):
        rep = one("replay")
        worst = max(
            worst, cmp(f"micro replay{k} vs eager2", rep[0], rep[1], e1[0], e1[1])
        )
    print("EQ micro stats", runner.stats(), flush=True)
    print(
        f"EQ GATE global rel_rms worst replay {worst:.3e} (gate <= 5.1e-5 class)",
        flush=True,
    )
    miss = [n for n in e1[1] if n not in rep[1]]
    extra = [n for n in rep[1] if n not in e1[1]]
    print(
        "EQ grads: eager",
        len(e1[1]),
        "micro",
        len(rep[1]),
        "missing",
        miss[:8],
        "extra",
        extra[:8],
        flush=True,
    )
    # not frozen: consecutive replays without reseeding
    _seed.seed_everything(7, deterministic=False)
    l1 = one("noreseed1", reseed=False)[0]
    l2 = one("noreseed2", reseed=False)[0]
    print(
        "EQ RNG replay losses (no reseed) run1",
        [round(x, 5) for x in l1],
        "run2",
        [round(x, 5) for x in l2],
        "all distinct",
        len(set(l1 + l2)) == len(l1 + l2),
        flush=True,
    )
    # a seed -> the same loss twice (reproducible), and equal to eager under the same
    # seed
    _seed.seed_everything(55, deterministic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg1 = float(model.training_step(dict(batch0), 0))
    _seed.seed_everything(55, deterministic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg2 = float(model.training_step(dict(batch0), 0))
    runner.off = "test: eager"
    _seed.seed_everything(55, deterministic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        le = float(model.training_step(dict(batch0), 0))
    _seed.seed_everything(56, deterministic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        le2 = float(model.training_step(dict(batch0), 0))
    runner.off = ""
    print(
        f"EQ RNG seed 55: graph {lg1:.6f} graph-again {lg2:.6f} eager {le:.6f} | "
        f"eager seed 56 {le2:.6f}",
        flush=True,
    )
    # weights change between replays (an optimiser step): the graph must read the new
    # weights
    with torch.no_grad():
        g = torch.Generator(device="cuda")
        g.manual_seed(1)
        for p in model.parameters():
            if p.requires_grad:
                p.add_(
                    0.01
                    * p.abs().mean()
                    * torch.randn(p.shape, device=p.device, generator=g)
                )
    _capture.weights_changed(opt)
    runner.off = "test: eager"
    ew = one("eager new weights")
    runner.off = ""
    gw = one("graph new weights")
    cmp(
        "micro after a weight update vs eager on the new weights",
        gw[0],
        gw[1],
        ew[0],
        ew[1],
    )
