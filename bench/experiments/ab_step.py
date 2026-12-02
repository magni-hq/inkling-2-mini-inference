"""Captured decode (m=1) and verify (m=2/4/8) step times of the one-request path, for A/B of kernel settings
between processes (INKLING_PDL, INKLING_SM10_PINS, ...). Every replay feeds new random tokens, so each step
routes to its own experts.

Modal: parity --args "INKLING_SM10_PINS=0 ab_step.py"
"""

import os
import sys

import torch

sys.path.insert(0, "/root")
from inkling_engine.batch import Batch, SeqChunk  # noqa: E402
from inkling_engine.cache import CacheSpec, InklingCache  # noqa: E402
from inkling_engine.config import InklingConfig  # noqa: E402
from inkling_engine.fused_model import FusedModel  # noqa: E402
from inkling_engine.weights import load_weights  # noqa: E402

path = sys.argv[1]
cfg = InklingConfig.from_pretrained(path)
w = load_weights(cfg, path)
cache = InklingCache(cfg, CacheSpec(slots=2, max_ctx=8192, ring=cfg.sliding_window + 64))
cache.enable_spec(8, 2)
fused = FusedModel(cfg, w, dense_fp8=True)
ws = fused.workspace(2048, 1)
ctx = 1024
torch.manual_seed(0)
prompt = torch.randint(1000, 60000, (ctx,)).tolist()
cache.reset_slot(0)
fused.forward(Batch.build([SeqChunk(0, 0, ctx, "last")], [prompt]), cache, ws)
flags = {k: v for k, v in os.environ.items() if k.startswith("INKLING_")}
res = {}
for m in (1, 2, 4, 8):
    batch = Batch.build([SeqChunk(0, ctx, m, "all")], [prompt[:m]])
    sws = fused.workspace(m, m, 16) if m > 1 else fused.workspace(1, 1)
    meta = fused.step_meta(batch)

    def step():
        if m > 1:
            return fused.forward(batch, cache, sws, meta, verify=True)
        return fused.forward(batch, cache, sws, meta, decode_state=True)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    toks = torch.randint(1000, 150000, (64, m), device="cuda")
    for i in range(10):
        batch.input_ids.copy_(toks[i])
        g.replay()
    torch.cuda.synchronize()
    times = []
    for rep in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for i in range(64):
            batch.input_ids.copy_(toks[i])
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) / 64)
    res[m] = sorted(times)[1]
print("AB", flags, " ".join(f"m={m}: {t:.3f} ms" for m, t in res.items()))
