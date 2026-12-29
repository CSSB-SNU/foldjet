import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import time

from common import *

out = sys.argv[1]
L = int(sys.argv[2])
K = int(sys.argv[3])
gc = C.GlobalConfig(use_bf16=True)
mc = C.get_model_config()
sc = mc.sampling_config
den = D.Denoiser(mc, gc)
d0 = make_inputs(L=L, K=K)
vars_ = den.init(jax.random.PRNGKey(0), d0)
root = "params" in vars_
flat = dict(np.load(out + "/params.npz"))
P = {"params": unflatten(flat)} if root else unflatten(flat)
apply_fn = lambda x: den.apply(P, x)
d = S.preprocess_diffusion_input(d0, jax.random.PRNGKey(1), zero_all_nonfixed=True)
sample = jax.jit(lambda dinp, key: S.sample_trajectory(dinp, key, apply_fn, sc)[0])
t0 = time.time()
o = sample(d, jax.random.PRNGKey(0))
jax.block_until_ready(o.protein.atom_positions)
first = time.time() - t0
ts = []
for i in range(7):
    t0 = time.time()
    o = sample(d, jax.random.PRNGKey(i + 1))
    jax.block_until_ready(o.protein.atom_positions)
    ts.append(time.time() - t0)
print(
    "UPSTREAM L",
    L,
    "K",
    K,
    "first(jit+run)",
    round(first, 2),
    "runs",
    [round(x, 3) for x in ts],
    flush=True,
)
