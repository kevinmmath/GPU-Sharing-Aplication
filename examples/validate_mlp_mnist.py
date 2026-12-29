"""
MLP (784-128-64-10) on MNIST - trains the same model locally and via gRPC and compares them.

    python examples/validate_mlp_mnist.py --host SERVER_IP --batch-size 32
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse, copy, gzip, hashlib, logging, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import fake_cuda
import fake_cuda.remote_client as rc

logging.getLogger("fake_cuda").setLevel(logging.ERROR)

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", default=50055, type=int)
parser.add_argument("--batch-size", default=32, type=int)
parser.add_argument("--iters", default=50, type=int, help="timed iterations (one warm-up is added)")
args = parser.parse_args()

LR, DATA = 0.1, os.path.join(os.path.dirname(__file__), "..", "data")


def mnist(name, md5, offset):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve("https://ossci-datasets.s3.amazonaws.com/mnist/" + name, path)
    with open(path, "rb") as f:
        raw = f.read()
    if hashlib.md5(raw).hexdigest() != md5:
        sys.exit(f"Bad checksum: {path}. Delete it and run again.")
    return np.frombuffer(gzip.decompress(raw), np.uint8, offset=offset)


# ── Data and model (fixed seed) ───────────────────────────────────────────────
torch.manual_seed(42)
images = mnist("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", 16).reshape(-1, 784)
labels = mnist("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", 8)
order = torch.randperm(len(images))[:(args.iters + 1) * args.batch_size].reshape(-1, args.batch_size).numpy()
batches = [(torch.tensor((images[i] / 255.0 - 0.1307) / 0.3081, dtype=torch.float32),
            torch.tensor(labels[i], dtype=torch.int64)) for i in order]
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
loss_fn = nn.CrossEntropyLoss()


def train(model, sync=lambda t: t):
    """One SGD step per batch. Returns the losses and the time of each step in ms, without the warm-up."""
    losses, ms = [], []
    for x, y in batches:
        start = time.perf_counter()
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-LR)
                p.grad = None
        losses.append(sync(loss.detach()))
        ms.append((time.perf_counter() - start) * 1000)
    return losses, np.array(ms[1:])


# ── gRPC network instrumentation ──────────────────────────────────────────────
ops = size = errors = 0


def count(rpc, is_op):
    def call(request):
        global ops, size, errors
        errors += 1                                  # taken back if the call succeeds; after a
        response = rpc(request)                      # failure the shim silently runs the op locally
        errors -= not (is_op and response.error)
        ops += is_op
        size += request.ByteSize() + response.ByteSize()
        return response
    return call


# ── Run locally, then through the shim ────────────────────────────────────────
local, remote = copy.deepcopy(model), copy.deepcopy(model)
local_losses, local_ms = train(local)

fake_cuda.enable(host=args.host, port=args.port)
rc._stub.ExecuteOp, rc._stub.FetchTensor = count(rc._stub.ExecuteOp, True), count(rc._stub.FetchTensor, False)
remote_losses, remote_ms = train(remote, fake_cuda.sync)
n = len(batches)
ops_iter, kb_iter = ops / n, size / n / 1024
for p in remote.parameters():
    fake_cuda.sync(p)
fake_cuda.disable()

# ── Results ───────────────────────────────────────────────────────────────────
loss_diff = max(abs(a.item() - b.item()) for a, b in zip(local_losses, remote_losses))
max_diff = max((a - b).abs().max().item() for a, b in zip(local.parameters(), remote.parameters()))
passed = loss_diff < 1e-5 and max_diff < 1e-5 and errors == 0
print("=" * 60 + f"\n  MLP on MNIST - batch size {args.batch_size}, {args.iters} iterations (+ 1 warm-up)\n" + "=" * 60)
for name, losses, ms in (("Local", local_losses, local_ms), ("Remote", remote_losses, remote_ms)):
    print(f"  {name:<6} loss       : {losses[0].item():.6f} -> {losses[-1].item():.6f}")
    print(f"  {name:<6} time       : {ms.mean():.2f} +/- {ms.std(ddof=1):.2f} ms per iteration")
    print(f"  {name:<6} throughput : {args.batch_size * 1000 / ms.mean():.2f} samples/s")
print("-" * 60)
print(f"  Loss diff         : {loss_diff:.2e}")
print(f"  Max elem diff     : {max_diff:.2e} (final weights)")
print(f"  Failed ops        : {errors}")
print(f"  Slowdown ratio    : {remote_ms.mean() / local_ms.mean():.2f}x")
print(f"  Ops sent          : {ops_iter:.0f} per iteration")
print(f"  Time per op       : {remote_ms.mean() / ops_iter:.2f} ms")
print(f"  Network           : {kb_iter:.2f} KB per iteration")
print("  [PASS] remote training matches local" if passed else "  [FAIL] results differ by more than 1e-05")
print("=" * 60)
