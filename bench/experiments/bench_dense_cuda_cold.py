"""One-request FP8 dense GEMV (csrc/dense_gemv.cu): every compiled variant, weights rotated past L2.

B300 (2026-12-02): variant 0 at one block per SM is the fastest compiled variant (w_all 7.7-8.0 us, wo 3.5 us at
m=1). Deeper rings (4-5 stages) were 14-17% faster here but slower inside real steps (ab_step.py), so not kept.
Grids above one block per SM deadlock under PDL.

Modal: parity --args "bench_dense_cuda_cold.py"
"""

import sys

import torch

sys.path.insert(0, "/root")
from inkling_engine.ops import cuda_ext as cx  # noqa: E402

print(torch.cuda.get_device_name(0))
sms = torch.cuda.get_device_properties(0).multi_processor_count
torch.manual_seed(0)


class W:  # the fields cx.fp8_gemv reads
    def __init__(self, r, k):
        self.w8 = (torch.randn(r, k, device="cuda") * 0.3).to(torch.float8_e4m3fn).view(torch.uint8)
        self.scale = torch.rand(r, device="cuda") * 0.01 + 0.001


SHAPES = {"w_all": (8600 // 16 * 16, 2304), "wo": (2304, 3072)}
for name, (r, k) in SHAPES.items():
    copies = max(8, int(400e6 // (r * k)) + 1)  # > L2
    ws = [W(r, k) for _ in range(copies)]
    for m in (1, 8):
        x = (torch.randn(1, m, k, device="cuda") * 0.5).to(torch.bfloat16)
        out = torch.empty(m, r, dtype=torch.bfloat16, device="cuda")
        res = []
        ref = None
        for variant in range(4):
            for grid in (sms,):  # one block per SM at most: larger grids deadlock under PDL
                try:
                    def run():
                        for w in ws:
                            cx.fp8_gemv(x, w, out, variant=variant, grid=grid)
                    run()
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        run()
                    g.replay()
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(5):
                        g.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    us = e0.elapsed_time(e1) / 5 / copies * 1e3
                except Exception as e:  # noqa: BLE001
                    print(f"  {name} m={m} variant {variant} grid {grid}: {type(e).__name__} {str(e)[:80]}")
                    continue
                cx.fp8_gemv(x, ws[0], out, variant=variant, grid=grid)
                if ref is None:
                    ref = out.clone()
                res.append((us, variant, grid, torch.equal(out, ref)))
        base = next(u for u, v, g, _ in res if v == 0 and g == sms)
        mb = r * k / 1e6
        print(f"{name} [{r}x{k}] m={m}: shipped (variant 0, grid {sms}) {base:.2f} us ({mb / base * 1e-3 * 1e6 / 1e3:.0f} GB/s)")
        for us, v, g, eq in sorted(res)[:6]:
            print(f"    {us:6.2f} us ({mb / us * 1e3:5.0f} GB/s)  variant {v} grid {g}  same bits: {eq}")
