"""
Validation script for Linear Regression - trains the same model locally and via gRPC and compares them.

Parameters from the paper: y = 2.5x + 1.3, x in [-5, 5], batch sizes 32 to 512, 1,000 epochs,
learning rate 0.001, seed 42, tolerance 1e-5. Each epoch is one gradient step on the full batch.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import copy
import logging
import time
import torch
import torch.nn as nn
import fake_cuda
import fake_cuda.remote_client as rc
from rpc_utils import _CLIENT_REGISTRY

logging.getLogger("fake_cuda").setLevel(logging.ERROR)

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", default=50055, type=int)
parser.add_argument("--epochs", default=1000, type=int)
parser.add_argument("--batch-sizes", default=[32, 64, 128, 256, 512], type=int, nargs="+")
args = parser.parse_args()

LR = 0.001
loss_fn = nn.MSELoss()


def train(model):
    """Forward, backward and SGD update, repeated for every epoch. Returns the final loss."""
    for _ in range(args.epochs):
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-LR)
                p.grad = None
    with torch.no_grad():
        return loss_fn(model(x), y)


# ── gRPC network instrumentation ──────────────────────────────────────────────
ops = sent = received = errors = 0


def count(rpc, is_op):
    def call(request):
        global ops, sent, received, errors
        errors += 1                                  # taken back below if the call succeeds; after a
        response = rpc(request)                      # failure the shim silently runs the op locally
        errors -= not (is_op and response.error)
        ops += is_op
        sent += request.ByteSize()
        received += response.ByteSize()
        return response
    return call


def header(title):
    print("\n" + "=" * 60 + f"\n  {title}\n" + "=" * 60)


rows = []
for batch in args.batch_sizes:
    print(f"\n######## Batch size {batch} ########\n")
    # ── Data and model (fixed seed) ───────────────────────────────────────────────
    torch.manual_seed(42)
    x = torch.rand(batch, 1) * 10 - 5
    y = 2.5 * x + 1.3
    model = nn.Linear(1, 1)
    ops = sent = received = errors = 0

    # ── 1. LOCAL execution (ground truth) ─────────────────────────────────────────
    header("STEP 1: Local execution (ground truth)")
    local, remote = copy.deepcopy(model), copy.deepcopy(model)
    with torch.no_grad():
        print(f"  Initial loss       : {loss_fn(model(x), y).item():.6f}")
    start = time.perf_counter()
    local_loss = train(local)
    local_ms = (time.perf_counter() - start) * 1000
    print(f"  Local loss         : {local_loss.item():.6f}  after {args.epochs} epochs")
    print(f"  Local model        : y = {local.weight.item():.4f}x + {local.bias.item():.4f}")
    print(f"  Local duration     : {local_ms:.2f} ms")

    # ── 2. REMOTE execution ───────────────────────────────────────────────────────
    header(f"STEP 2: Remote execution via gRPC -> {args.host}:{args.port}")
    _CLIENT_REGISTRY.clear()   # forget tensor IDs of the previous batch size
    fake_cuda.enable(host=args.host, port=args.port)
    rc._stub.ExecuteOp = count(rc._stub.ExecuteOp, True)
    rc._stub.FetchTensor = count(rc._stub.FetchTensor, False)
    start = time.perf_counter()
    remote_loss = train(remote)
    for t in (remote_loss, remote.weight, remote.bias):
        fake_cuda.sync(t)
    remote_ms = (time.perf_counter() - start) * 1000
    fake_cuda.disable()
    print(f"  Remote loss        : {remote_loss.item():.6f}  after {args.epochs} epochs")
    print(f"  Remote model       : y = {remote.weight.item():.4f}x + {remote.bias.item():.4f}")
    print(f"  Remote duration    : {remote_ms:.2f} ms")

    # ── 3. COMPARE & BENCHMARK ────────────────────────────────────────────────────
    header("STEP 3: Comparison & Benchmarks")
    with torch.no_grad():
        out_local, out_remote = local(x), remote(x)
    max_diff = (out_local - out_remote).abs().max().item()
    loss_diff = abs(local_loss.item() - remote_loss.item())
    passed = torch.allclose(out_local, out_remote, rtol=0, atol=1e-5) and loss_diff < 1e-5 and errors == 0
    print(f"  Shape match    : {'[PASS]' if out_local.shape == out_remote.shape else '[FAIL]'}  {out_local.shape} vs {out_remote.shape}")
    print(f"  Max elem diff  : {'[PASS]' if max_diff < 1e-5 else '[FAIL]'}  {max_diff:.2e}")
    print(f"  Loss diff      : {'[PASS]' if loss_diff < 1e-5 else '[FAIL]'}  {loss_diff:.2e}")
    print(f"  Failed ops     : {'[PASS]' if errors == 0 else '[FAIL]'}  {errors}")
    print("-" * 60)
    print(f"  Local speed    : {local_ms:.2f} ms")
    print(f"  Remote speed   : {remote_ms:.2f} ms (includes network latency)")
    print(f"  Slowdown ratio : {remote_ms / local_ms:.2f}x")
    print(f"  Total Ops Sent : {ops} ({(ops - 3) / args.epochs:.0f} per epoch)")
    print(f"  Time per op    : {remote_ms / ops:.2f} ms")
    print(f"  Throughput     : {batch * args.epochs * 1000 / remote_ms:.2f} samples/s")
    print(f"  Payload Sent   : {sent / 1024:.2f} KB")
    print(f"  Payload Recv   : {received / 1024:.2f} KB")
    print(f"  Total Network  : {(sent + received) / 1024:.2f} KB")
    print("\n" + "=" * 60)
    print("  [PASS] VALIDATION PASSED - remote training matches local" if passed else "  [FAIL] Results differ - see above")
    print("=" * 60 + "\n")
    rows.append((batch, local_ms, remote_ms, ops, batch * args.epochs, (sent + received) / 1024, passed))

# ── Batch-size sweep summary ──────────────────────────────────────────────────
print("=" * 95)
print("  BATCH SIZE SWEEP")
print("=" * 95)
print(f"  {'Batch':>5} {'Local (ms)':>11} {'Remote (ms)':>12} {'Slowdown':>10} {'Ops':>7} {'ms/op':>8} {'Samples/s':>11} {'KB':>10}  Result")
for batch, local_t, remote_t, n_ops, samples, kb, ok in rows:
    print(f"  {batch:>5} {local_t:>11.2f} {remote_t:>12.2f} {remote_t / local_t:>9.2f}x {n_ops:>7} "
          f"{remote_t / n_ops:>8.2f} {samples * 1000 / remote_t:>11.2f} {kb:>10.2f}  {'PASS' if ok else 'FAIL'}")
print("=" * 95)
