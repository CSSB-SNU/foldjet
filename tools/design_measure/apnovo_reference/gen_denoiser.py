import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import json
import os

from common import *

out = sys.argv[1]
for bf16 in (True, False):
    gc = C.GlobalConfig(use_bf16=bf16)
    mc = C.get_model_config()
    den = D.Denoiser(mc, gc)
    d = make_inputs()
    params = (
        den.init(jax.random.PRNGKey(0), d)["params"]
        if "params" in den.init(jax.random.PRNGKey(0), d)
        else den.init(jax.random.PRNGKey(0), d)
    )
    if bf16:
        flat0 = flatten(params)
        print("NPARAMS", len(flat0), sum(v.size for v in flat0.values()))
        json.dump(
            {k: list(v.shape) for k, v in flat0.items()},
            open(out + "/param_shapes.json", "w"),
            indent=0,
        )
        flat = (
            real_params(os.environ["APN_WEIGHTS"])
            if os.environ.get("APN_WEIGHTS")
            else randomise(params)
        )  # random-init unless the user points at their own weights
        np.savez(out + "/params.npz", **flat)
        r = np.random.RandomState(0)
        wk, bk = jax.random.split(jax.random.PRNGKey(42))
        np.savez(
            out + "/fourier.npz",
            w=np.asarray(jax.random.normal(wk, [256])),
            b=np.asarray(jax.random.uniform(bk, [256])),
        )
    P = (
        {"params": unflatten(flat)}
        if "params" in den.init(jax.random.PRNGKey(0), d)
        else unflatten(flat)
    )
    res = den.apply(P, d)
    tag = "bf16" if bf16 else "fp32"
    np.savez(
        out + f"/den_{tag}.npz",
        coords=np.asarray(res.denoised_coords),
        logits=np.asarray(res.denoised_aatype_logits),
        motif=np.asarray(res.predicted_motif_indices_mask_logits),
        cu=np.asarray(res.coords_uncertainty),
        su=np.asarray(res.seq_uncertainty),
    )
    if bf16:
        di = {}

        def put(prefix, o):
            import dataclasses

            for f in dataclasses.fields(o):
                v = getattr(o, f.name)
                if v is None:
                    continue
                if dataclasses.is_dataclass(v):
                    put(prefix + f.name + ".", v)
                else:
                    di[prefix + f.name] = np.asarray(v)

        put("", d)
        np.savez(out + "/inputs.npz", **di)
    print(tag, "done", float(jnp.abs(res.denoised_coords).max()))
