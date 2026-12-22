import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dataclasses

from common import *

out = sys.argv[1]
gc = C.GlobalConfig(use_bf16=True)
mc = C.get_model_config()
sc = mc.sampling_config
den = D.Denoiser(mc, gc)
d0 = make_inputs()
vars_ = den.init(jax.random.PRNGKey(0), d0)
root = "params" in vars_
flat = dict(np.load(out + "/params.npz"))
P = {"params": unflatten(flat)} if root else unflatten(flat)
apply_fn = lambda x: den.apply(P, x)
# preprocess exactly as upstream does, then initialise
rng = jax.random.PRNGKey(7)
preproc_rng, sample_rng = jax.random.split(rng)
# make the state centred on the fixed motif like real input: use upstream preprocess
d = S.preprocess_diffusion_input(d0, preproc_rng, zero_all_nonfixed=True)
traj_keys, dinput, st, qt, start = S._init_sampling(d, sample_rng, sc)
np.savez(
    out + "/sched.npz",
    struct=np.asarray(st),
    seq=np.asarray(qt),
    alpha=np.asarray(jax.vmap(S.masked_sequence_alpha)(qt)),
)


# the preprocessed static inputs + initial state
def dump(prefix, o, di):
    for f in dataclasses.fields(o):
        v = getattr(o, f.name)
        if v is None:
            continue
        if dataclasses.is_dataclass(v):
            dump(prefix + f.name + ".", v, di)
        else:
            di[prefix + f.name] = np.asarray(v)


di = {}
dump("", dinput, di)
np.savez(out + "/s_init.npz", **di)
np.savez(
    out + "/s_pre.npz",
    **{k: v for k, v in (lambda dd: (dump("", d, dd), dd)[1])({}).items()},
)
want = {0, 1, 2, 100, 300, 500, 700, 900, 998, 999}
jstep = jax.jit(lambda c, ti, k: S.step(c, ti, st, qt, k, apply_fn, sc))
snaps = {}
cur = dinput
for t in range(sc.num_timesteps):
    key = traj_keys[t]
    sk, qk = jax.random.split(key)
    nk, _, ck = jax.random.split(sk, 3)
    xs, _, _ = jax.random.split(qk, 3)
    nx = jax.random.normal(nk, cur.protein.atom_positions.shape)
    nc = jax.random.normal(ck, cur.crop_cond_atom_positions.shape)
    gu = jax.random.gumbel(xs, (cur.protein.aatype.shape[0], 21))
    nxt, dout = jstep(cur, jnp.int32(t), key)
    if t in want:
        before = {}
        dump("", cur, before)
        np.savez(
            out + f"/step_{t}.npz",
            noise_x=np.asarray(nx),
            noise_c=np.asarray(nc),
            gumbel=np.asarray(gu),
            xt_after=np.asarray(nxt.protein.atom_positions),
            aa_after=np.asarray(nxt.protein.aatype),
            sc_after=np.asarray(nxt.self_cond_atom_positions),
            logits=np.asarray(dout.denoised_aatype_logits),
            **{"b." + k: v for k, v in before.items()},
        )
    cur = nxt
    if t % 100 == 0:
        print(
            "step",
            t,
            float(jnp.abs(cur.protein.atom_positions).max()),
            int((cur.protein.aatype == 64).sum()),
            flush=True,
        )
fin = apply_fn(cur)
np.savez(
    out + "/final.npz",
    coords=np.asarray(fin.denoised_coords),
    aatype=np.asarray(cur.protein.aatype),
    xt=np.asarray(cur.protein.atom_positions),
)
