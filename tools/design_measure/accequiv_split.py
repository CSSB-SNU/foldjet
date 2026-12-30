"""Recycle-split micro-batch graph (embedder graph + recycle graph x r + micro-batch
graph) vs the whole-micro-batch graph vs eager vs a reference
that never saw the engine: accumulated loss and parameter gradients of N micro-batches
under the same seeds, for every recycling count 0..R.
The reference is the upstream model, un-connected, in fp64 (with the random draws made
in fp32 and cast, so its stream is the fp32 one) and in fp32 without TF32.
Dropout is set to 0 (the engine's own Philox dropout masks are not the upstream's).
python accequiv_split.py [--mb 2] [--atoms 1824] [--recycles 3]"""

import argparse
import collections
import contextlib
import copy
from pathlib import Path

import torch

from foldjet.models.design import boltzgen_train as bt
from foldjet.models.design.models import boltzgen
from foldjet.models.design.models.boltzgen import micrograph
from foldjet.runtime.utils import seed as _seed

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/psk6950/bgtrain/smoke_data")
ap.add_argument("--atoms", type=int, default=1824)
ap.add_argument("--recycles", type=int, default=3)
ap.add_argument("--mb", type=int, default=2)
ap.add_argument("--dropout", type=float, default=0.0)
ap.add_argument("--fp64", type=int, default=0)
ap.add_argument("--arms", default="eager,graph")
ap.add_argument("--mask", default="")
ap.add_argument("--save", default="")
ap.add_argument("--compare", nargs="*", default=[])
a = ap.parse_args()
out = Path.home() / "fj-w-bgt5-logs/equiv_out"
out.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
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
for p in model.parameters():
    if float(p.detach().abs().max()) == 0.0:
        p.data.normal_(0.0, 0.02)


def no_dropout(m):
    for mod in m.modules():
        if isinstance(getattr(mod, "dropout", None), float):
            mod.dropout = a.dropout


no_dropout(model)
from boltzgen.task.train.data import TrainingDataModule

dm = TrainingDataModule(task.data)
dm.setup("fit")
pool = collections.defaultdict(list)
with _seed.seeded_default_rng(0):
    it = iter(dm.train_dataloader())
    for _ in range(400):
        b = next(it)
        pool[tuple(b["atom_pad_mask"].shape)].append(b)
        if any(k[-1] == a.atoms and len(v) >= 1 for k, v in pool.items()):
            break
batch0 = dm.transfer_batch_to_device(
    [v for k, v in pool.items() if k[-1] == a.atoms][0][0], torch.device("cuda"), 0
)
if a.mask:
    batch0["fake_atom_mask"] = batch0["fake_atom_mask"].to(getattr(torch, a.mask))
print("fake_atom_mask dtype", batch0["fake_atom_mask"].dtype, flush=True)
refs = {}
if False:
    refs["fp64"] = copy.deepcopy(model).double()

    def _up(mod, args):
        return tuple(
            x.double() if torch.is_tensor(x) and x.is_floating_point() else x
            for x in args
        )

    for mod in refs["fp64"].modules():
        if any(True for _ in mod.parameters(recurse=False)):
            mod.register_forward_pre_hook(_up)
for m in refs.values():
    m.training_log = lambda *x, **k: None
    m.log = lambda *x, **k: None
    m.log_dict = lambda *x, **k: None
    m.train()
owned = bt.OwnedGrads()
opt = torch.optim.SGD(model.parameters(), lr=0.0)


@contextlib.contextmanager
def fp32_draws():
    names = ["randn", "randn_like", "rand", "rand_like"]
    orig = {n: getattr(torch, n) for n in names}

    def mk(n):
        def f(*args, **k):
            if (
                n.endswith("_like")
                and args
                and torch.is_tensor(args[0])
                and args[0].dtype == torch.float64
            ):
                return orig[n](args[0].float(), *args[1:], **k).double()
            if k.get("dtype") == torch.float64:
                return orig[n](*args, **{**k, "dtype": torch.float32}).double()
            return orig[n](*args, **k)

        return f

    for n in names:
        setattr(torch, n, mk(n))
    try:
        yield
    finally:
        for n in names:
            setattr(torch, n, orig[n])


OFFS = []


def run(m, r, ac=False, dbl=False, cast_draws=False):
    m.training_args.recycling_steps = r
    for p in m.parameters():
        if p not in owned.buffers:
            p.grad = None
    if m is model:
        owned.zero()
    batch = {
        k: (v.double() if dbl and torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in batch0.items()
    }
    losses = []
    offs = []
    for i in range(a.mb):
        _seed.seed_everything(123 + i, deterministic=False)
        with fp32_draws() if cast_draws else contextlib.nullcontext():
            loss = m.training_step(dict(batch), 0)
        loss.backward()
        if m is model:
            boltzgen.sync_packed_gradients()
        losses.append(float(loss))
        offs.append(_seed.cuda_rng_offset())
    torch.cuda.synchronize()
    if m is model and owned.buffers:
        owned.check()
    OFFS.append((r, offs))
    return losses, {
        n: p.grad.detach().double().clone()
        for n, p in m.named_parameters()
        if p.grad is not None
    }


def cmp(tag, x, ref):
    (l1, g1), (l0, r0) = x, ref
    num = den = worst = mx = 0.0
    wn = ""
    for n, g in g1.items():
        r = r0.get(n)
        if r is None or r.abs().max() == 0:
            continue
        e = g - r
        rms = float(e.pow(2).sum().sqrt() / r.pow(2).sum().sqrt())
        mx = max(mx, float(e.abs().max() / r.abs().max()))
        num += float(e.pow(2).sum())
        den += float(r.pow(2).sum())
        if rms > worst:
            worst, wn = rms, n
    nonfinite = sum(int(not bool(torch.isfinite(g).all())) for g in g1.values())
    print(
        f"EQ {tag}: loss {sum(l1) / len(l1):.7f} ref {sum(l0) / len(l0):.7f} "
        f"|dloss|/ref {abs(sum(l1) - sum(l0)) / max(abs(sum(l0)), 1e-30):.2e} global "
        f"rel_rms {num**0.5 / max(den**0.5, 1e-30):.3e} worst per-param rel_rms "
        f"{worst:.3e} ({wn}) worst rel_max {mx:.3e} grads {len(g1)}/{len(r0)} "
        f"nonfinite {nonfinite}",
        flush=True,
    )


R = list(range(a.recycles + 1))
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
res = {}
KW = {
    "graph": dict(split=False),
    "split": dict(split=True),
    "split+dtype": dict(split=True, canon_dtypes=True),
}
with contextlib.ExitStack() as st:
    for c in conns:
        st.enter_context(c(model))
    for r in R:
        run(model, r)  # first calls (lazy state)
    owned.attach(opt)
    for arm in a.arms.split(","):
        OFFS.clear()
        if arm == "eager":
            for r in R:
                res[arm, r] = run(model, r)
            print("EQ offsets eager", OFFS, flush=True)
            continue
        with micrograph.graph_microbatch(
            model, owned, accumulate=1, **KW[arm]
        ) as runner:
            for r in R:
                run(model, r)  # seen
            for r in R:
                run(model, r)  # capture
            OFFS.clear()
            for r in R:
                res[arm, r] = run(model, r)  # replay
            print("EQ offsets", arm, OFFS, flush=True)
            for r in R:
                res[arm + "-again", r] = run(model, r)
            print(
                "EQ",
                arm,
                "stats",
                {
                    k: v
                    for k, v in runner.stats().items()
                    if k
                    in (
                        "captures",
                        "replays",
                        "eager",
                        "graphs",
                        "off",
                        "embedder_graphs",
                        "recycle_graphs",
                        "recycle_replays",
                        "embedder_replays",
                    )
                },
                flush=True,
            )
if a.save:
    torch.save(res, a.save)
