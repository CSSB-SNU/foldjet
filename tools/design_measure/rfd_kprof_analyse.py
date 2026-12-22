"""rfd_kprof_analyse.py TRACE.json: rank GPU kernels of a torch.profiler chrome trace
(with_stack) by total time and
attribute each to the innermost foldjet / foldjet_engine python frames (+ the innermost
aten op) that launched it."""

import collections
import json
import re
import sys

REL = re.compile(
    r"^(attn_ops|b200_fp8|b200_infer|b200_train|back_fused|backward_fused|_bounded|_capture|contract_sm80|gate_elem|h100_b1|h100_b200style_aux|h100_b200style_bwd_rows|h100_b200style_d384_tmasave|h100_b200style_direct|h100_b200style_dpl_pipeline|h100_b200style_dtl|h100_b200style_emitxn_tma|h100_b200style_fp8|h100_b200style_gemm|h100_b200style_k1_prefetch|h100_b200style_k1_uring|h100_b200style_k3gate|h100_b200style_mskip|h100_b200style_pairwrite|h100_b200style|h100_b200style_reorder|h100_b200style_scalar_tmasave|h100_b200style_ss|h100_b200style_ss_regtune|h100_b200style_ss_saved|h100_b200style_static|h100_b200style_tmasave|h100_b7|_h100_bmm_lt_bidir|_h100_bmm_lt_uni|_h100_bmm|_h100_bmm_rect|h100_d64_b200gate|_h100_driver|_h100_fp8|h100_inference|_h100_infer_kernel|_h100_launch|_h100_manifest|h100_native|h100_output|_h100_pack|_h100_runtime|h100_single_b7|h100_single_output|h100_single|h100_training|h100_uni_d64_b200gate|h100_uni_wide_inference|h100_uni_wide_training|h100_wide_inference|h100_wide_training|ops|output_fused|primitives|rfd4_ae|rfd4_embed|rfd4_heads|rfd4_native|rfd4_prebuild|rfd4|rfd4_seqfeat|sm120_fp8|sm80|sm80_wide512|sm80_wide|train_ops|triangle)\.py\("
)


def sweep(evs, launches):
    """evs: nested intervals (one tid); launches: [(ts, corr)] -> {corr: stack list at
    ts}"""
    evs.sort(key=lambda e: (e["ts"], -e["dur"]))
    launches.sort()
    out = {}
    stack = []
    li = 0
    for e in evs:
        while li < len(launches) and launches[li][0] < e["ts"]:
            ts, c = launches[li]
            while stack and stack[-1][0] < ts:
                stack.pop()
            out[c] = [n for _, n in stack]
            li += 1
        while stack and stack[-1][0] <= e["ts"]:
            stack.pop()
        stack.append((e["ts"] + e["dur"], e["name"]))
    while li < len(launches):
        ts, c = launches[li]
        while stack and stack[-1][0] < ts:
            stack.pop()
        out[c] = [n for _, n in stack]
        li += 1
    return out


def main(path):
    ev = json.load(open(path))["traceEvents"]
    kern = [
        e
        for e in ev
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e
    ]
    launch = {}
    for e in ev:
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get(
            "args", {}
        ):
            launch[e["args"]["correlation"]] = e
    py = collections.defaultdict(list)
    ops = collections.defaultdict(list)
    lau = collections.defaultdict(list)
    for e in ev:
        c = e.get("cat")
        if c == "python_function":
            if not REL.search(e["name"]):
                continue
            py[(e["pid"], e["tid"])].append(e)
        elif c == "cpu_op":
            ops[(e["pid"], e["tid"])].append(e)
    for corr, e in launch.items():
        lau[(e["pid"], e["tid"])].append((e["ts"], corr))
    pystack, opstack = {}, {}
    for key, ls in lau.items():
        pystack.update(sweep(py.get(key, []), list(ls)))
        opstack.update(sweep(ops.get(key, []), list(ls)))

    def short(n):
        return re.sub(r"<.*", "", n)[:100]

    def label(c):
        st = pystack.get(c, [])
        rel = [s for s in st]
        return " > ".join(rel[-2:]) if rel else "-"

    tot = sum(k["dur"] for k in kern)
    rows = collections.defaultdict(lambda: [0.0, 0])
    byop = collections.defaultdict(lambda: [0.0, 0])
    bylab = collections.defaultdict(lambda: [0.0, 0])
    for k in kern:
        c = k["args"].get("correlation")
        lab = label(c)
        opn = (opstack.get(c) or ["-"])[-1]
        name = short(k["name"])
        r = rows[(lab, opn, name)]
        r[0] += k["dur"]
        r[1] += 1
        b = byop[(opn, name)]
        b[0] += k["dur"]
        b[1] += 1
        l = bylab[lab]
        l[0] += k["dur"]
        l[1] += 1
    print(f"AN kernels={len(kern)} total {tot / 1e3:.2f} ms")
    for lab, (t, n) in sorted(bylab.items(), key=lambda x: -x[1][0])[:40]:
        print(f"AN lab  {t / 1e3:8.2f} ms {100 * t / tot:5.1f} % n={n:6d} {lab}")
    for (lab, opn, name), (t, n) in sorted(rows.items(), key=lambda x: -x[1][0])[:120]:
        print(
            f"AN site {t / 1e3:8.2f} ms {100 * t / tot:5.1f} % n={n:6d} "
            f"avg={t / n:6.1f}us {opn[:28]:28s} {name[:60]:60s} | {lab}"
        )


main(sys.argv[1])
