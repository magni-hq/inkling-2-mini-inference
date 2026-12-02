"""Per-kernel cost of one decode/verify step run eagerly (no CUDA graph, so the profiler sees every kernel),
next to the captured graph's replay time: the gap between the two is launch and dependency latency.

Modal: parity --args "INKLING_PDL=0 prof_step_eager.py [m] [fp8|bf16]"   (m = tokens in the step: 1 decode, 2/4/8 verify)
"""

import collections
import sys
import time

import torch

sys.path.insert(0, "/root")
from inkling_engine.batch import Batch, SeqChunk  # noqa: E402
from inkling_engine.cache import CacheSpec, InklingCache  # noqa: E402
from inkling_engine.config import InklingConfig  # noqa: E402
from inkling_engine.fused_model import FusedModel  # noqa: E402
from inkling_engine.weights import load_weights  # noqa: E402

path = sys.argv[1]
m = int(sys.argv[2]) if len(sys.argv) > 2 else 1
fp8 = (sys.argv[3] if len(sys.argv) > 3 else "fp8") == "fp8"
print(torch.cuda.get_device_name(0), f"m={m} dense_fp8={fp8}")

cfg = InklingConfig.from_pretrained(path)
w = load_weights(cfg, path)
cache = InklingCache(cfg, CacheSpec(slots=2, max_ctx=8192, ring=cfg.sliding_window + 64))
if m > 1:
    cache.enable_spec(8, 2)
fused = FusedModel(cfg, w, dense_fp8=fp8)
print("one-request CUDA kernels:", fused.single_user)
ws = fused.workspace(2048, 1)
ctx = 512
prompt = torch.randint(1000, 60000, (ctx + m,)).tolist()
cache.reset_slot(0)
fused.forward(Batch.build([SeqChunk(0, 0, ctx, "last")], [prompt[:ctx]]), cache, ws)
batch = Batch.build([SeqChunk(0, ctx, m, "all")], [prompt[ctx:ctx + m]])
sws = fused.workspace(m, m, 16) if m > 1 else fused.workspace(1, 1)
meta = fused.step_meta(batch)


def step():  # as the engine's graphs: decode keeps its state, verify keeps candidates (FusedDecodeGraph, VerifyGraph)
    if m > 1:
        return fused.forward(batch, cache, sws, meta, verify=True)
    return fused.forward(batch, cache, sws, meta, decode_state=True)


for _ in range(3):
    step()
torch.cuda.synchronize()
n = 30
t0 = time.time()
for _ in range(n):
    step()
torch.cuda.synchronize()
eager_ms = (time.time() - t0) / n * 1e3

g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    step()
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g):
    step()
for _ in range(5):
    g.replay()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(200):
    g.replay()
torch.cuda.synchronize()
graph_ms = (time.time() - t0) / 200 * 1e3

from torch.profiler import ProfilerActivity, profile  # noqa: E402

reps = 5
with profile(activities=[ProfilerActivity.CUDA]):  # the first session of a process records nothing (CUPTI, cu130)
    step()
    torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(reps):
        step()
    torch.cuda.synchronize()
by = collections.defaultdict(lambda: [0, 0.0])
for e in prof.key_averages():
    t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
    if t > 0:
        by[e.key[:70]][0] += e.count
        by[e.key[:70]][1] += t
kern = sum(c for c, _ in by.values()) / reps
busy = sum(t for _, t in by.values()) / reps / 1e3
print(f"step: graph {graph_ms:.2f} ms | eager {eager_ms:.2f} ms | {kern:.0f} kernels, GPU busy {busy:.2f} ms "
      f"({busy / graph_ms * 100:.0f}% of the graph step), mean kernel {busy * 1e3 / max(kern, 1):.1f} us")
print(f"{'kernel':70s} {'n/step':>7s} {'us/step':>8s} {'us/call':>8s}")
for nm, (c, t) in sorted(by.items(), key=lambda x: -x[1][1])[:40]:
    print(f"{nm:70s} {c / reps:7.0f} {t / reps:8.1f} {t / c:8.2f}")
