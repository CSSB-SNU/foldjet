"""The fused step against the eager loop, in the real PXDesign environment (toy graphed denoiser): bitwise equality, reuse, NaN-free."""
import sys
import torch
from foldjet import config
from foldjet.design import pxdesign
from foldjet.design.pxdesign import core
from pxdesign.model import pxdesign as released
from protenix.model.generator import InferenceNoiseScheduler


def toy(x, t, **_k):
    return 0.9 * x + 0.01 * t[..., None, None] * torch.tanh(x)


class Den:
    def __init__(self):
        class Toy(torch.nn.Module):
            def forward(self, x_noisy, t_hat_noise_level, input_feature_dict, s_inputs, s_trunk, z_trunk, inplace_safe=False, chunk_size=None, use_conditioning=True):
                return toy(x_noisy, t_hat_noise_level) + 1e-3 * s_trunk.sum()
        self.module = Toy().cuda().eval()
        self.forward = core._graphed_step(self.module)

    def __call__(self, **kw):
        return self.forward(**kw)


def run(fused, den, n_sample=14, steps=40, eta=None):
    core._RUN["seed"] = 7
    schedule = InferenceNoiseScheduler()(N_step=steps, device=torch.device("cuda"))
    single = torch.linspace(-1, 1, 4, device="cuda")[None]
    features = {"atom_to_token_idx": torch.zeros(37, dtype=torch.long, device="cuda")}
    with config.scoped_config({"design.pxdesign.fused_step": fused}), torch.no_grad():
        return released.sample_diffusion(denoise_net=den, input_feature_dict=features, s_inputs=single, s_trunk=single, z_trunk=single, noise_schedule=schedule,
                                         N_sample=n_sample, diffusion_chunk_size=10, step_scale_eta=eta or {"type": "linear", "min": 1.0, "max": 2.5})


ok = True
with core.unblocked_sampler():
    for steps, n in ((40, 14), (24, 25), (200, 10)):
        eager = run(False, Den(), n, steps)
        den = Den()
        fused = run(True, den, n, steps)
        prog = den.forward.engine_runner.program is not None
        again = run(True, den, n, steps)
        same = bool(torch.equal(eager, fused)) and bool(torch.equal(eager, again))
        print(f"steps {steps} N {n}: program {prog} captured {den.forward.engine_runner.captured} refills {den.forward.engine_runner.refills} bitwise-equal {same} finite {bool(torch.isfinite(fused).all())}", flush=True)
        ok &= prog and same
print("FUSED CHECK", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
