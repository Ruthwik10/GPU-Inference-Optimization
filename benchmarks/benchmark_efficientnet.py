import torch
import time
from torch.profiler import profile, record_function, ProfilerActivity
from torch.cuda.amp import autocast
from models.efficientnet import load_model
import pandas as pd
import os

# -------------------
# Config
# -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
iters = 50
profiler_iters = 20

os.makedirs("../profiling/torch_profiler", exist_ok=True)
os.makedirs("../results", exist_ok=True)

# -------------------
# Load model
# -------------------
model = load_model(device)
dummy_input = torch.randn(1, 3, 224, 224, device=device)

# -------------------
# Warm-up
# -------------------
for _ in range(10):
    _ = model(dummy_input)
torch.cuda.synchronize()

# -------------------
# Baseline FP32 Benchmark
# -------------------
start = time.time()
for _ in range(iters):
    _ = model(dummy_input)
torch.cuda.synchronize()
baseline_latency = (time.time() - start) / iters * 1000
print(f"[FP32] Avg latency: {baseline_latency:.2f} ms")

# -------------------
# PyTorch Profiler
# -------------------
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    for _ in range(profiler_iters):
        with record_function("model_inference"):
            _ = model(dummy_input)

prof_file = "../profiling/torch_profiler/efficientnet_trace.json"
prof.export_chrome_trace(prof_file)
print(f"Profiler JSON saved: {prof_file}")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

# -------------------
# FP16 / Mixed Precision Benchmark
# -------------------
for _ in range(10):
    with autocast():
        _ = model(dummy_input)
torch.cuda.synchronize()

start = time.time()
for _ in range(iters):
    with autocast():
        _ = model(dummy_input)
torch.cuda.synchronize()
fp16_latency = (time.time() - start) / iters * 1000
speedup = baseline_latency / fp16_latency
print(f"[FP16] Avg latency: {fp16_latency:.2f} ms, Speedup: {speedup:.2f}x")

# -------------------
# Save results
# -------------------
df = pd.DataFrame({
    "Precision": ["FP32", "FP16"],
    "Latency_ms": [baseline_latency, fp16_latency],
    "Speedup": [1.0, speedup]
})
df.to_csv("../results/latency.csv", index=False)
print("Latency results saved to ../results/latency.csv")
