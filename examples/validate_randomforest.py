"""
Validation script for Regression with Random Forest — confirms remote execution produces IDENTICAL results to local.

Uses a PyTorch-based Random Forest model, runs once locally and once via gRPC,
compares outputs element-by-element, and benchmarks execution speed & network payload size.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import time
import logging
import torch
import torch.nn as nn
import fake_cuda
import fake_cuda.remote_client as rc
from rpc_utils import _CLIENT_REGISTRY

# Suppress client-side verbose logs to only display step progression and comparisons
logging.getLogger("fake_cuda").setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", default=50055, type=int)
parser.add_argument("--batch-sizes", default=[32, 64, 128, 256, 512], type=int, nargs="+")
args = parser.parse_args()

# ── Decision Tree & Random Forest implementation in pure PyTorch ──────────────

class DecisionTreeRegressor(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        # 7 split nodes for a binary tree of depth 3
        self.register_buffer("split_features", torch.randint(0, num_features, (7,)))
        self.register_buffer("thresholds", torch.randn(7,))
        self.register_buffer("leaf_values", torch.randn(8,))

    def forward(self, x):
        # Level 0 split (root)
        d0 = x[:, self.split_features[0]] <= self.thresholds[0]
        
        # Level 1 splits
        d1 = x[:, self.split_features[1]] <= self.thresholds[1]
        d2 = x[:, self.split_features[2]] <= self.thresholds[2]
        
        # Level 2 splits
        d3 = x[:, self.split_features[3]] <= self.thresholds[3]
        d4 = x[:, self.split_features[4]] <= self.thresholds[4]
        d5 = x[:, self.split_features[5]] <= self.thresholds[5]
        d6 = x[:, self.split_features[6]] <= self.thresholds[6]
        
        # Leaf nodes
        leaf0_val = self.leaf_values[0]
        leaf1_val = self.leaf_values[1]
        leaf2_val = self.leaf_values[2]
        leaf3_val = self.leaf_values[3]
        leaf4_val = self.leaf_values[4]
        leaf5_val = self.leaf_values[5]
        leaf6_val = self.leaf_values[6]
        leaf7_val = self.leaf_values[7]
        
        # Route level 2 splits to leaves
        node3 = torch.where(d3, leaf0_val, leaf1_val)
        node4 = torch.where(d4, leaf2_val, leaf3_val)
        node5 = torch.where(d5, leaf4_val, leaf5_val)
        node6 = torch.where(d6, leaf6_val, leaf7_val)
        
        # Route level 1 splits
        node1 = torch.where(d1, node3, node4)
        node2 = torch.where(d2, node5, node6)
        
        # Route level 0 split (root)
        out = torch.where(d0, node1, node2)
        return out.unsqueeze(1)


class RandomForestRegressor(nn.Module):
    def __init__(self, num_features, num_trees=5):
        super().__init__()
        self.trees = nn.ModuleList([
            DecisionTreeRegressor(num_features)
            for _ in range(num_trees)
        ])

    def forward(self, x):
        outputs = [tree(x) for tree in self.trees]
        # Average the predictions of all trees
        return torch.stack(outputs).mean(dim=0)

# ── gRPC Network Instrumentation ──────────────────────────────────────────────

class NetworkMetrics:
    total_ops_sent = 0
    total_bytes_sent = 0
    total_bytes_received = 0
    
    @classmethod
    def reset(cls):
        cls.total_ops_sent = 0
        cls.total_bytes_sent = 0
        cls.total_bytes_received = 0

def instrument_grpc():
    if rc._stub is not None:
        original_execute_op = rc._stub.ExecuteOp
        
        def wrapped_execute_op(request, *args, **kwargs):
            NetworkMetrics.total_ops_sent += 1
            NetworkMetrics.total_bytes_sent += request.ByteSize()
            res = original_execute_op(request, *args, **kwargs)
            NetworkMetrics.total_bytes_received += res.ByteSize()
            return res
            
        rc._stub.ExecuteOp = wrapped_execute_op

        if hasattr(rc._stub, "FetchTensor"):
            original_fetch_tensor = rc._stub.FetchTensor
            
            def wrapped_fetch_tensor(request, *args, **kwargs):
                NetworkMetrics.total_bytes_sent += request.ByteSize()
                res = original_fetch_tensor(request, *args, **kwargs)
                NetworkMetrics.total_bytes_received += res.ByteSize()
                return res
                
            rc._stub.FetchTensor = wrapped_fetch_tensor
        else:
            print("  [WARN] 'FetchTensor' not found on gRPC stub (skipping sync instrumentation)")


def safe_sync(t):
    if hasattr(fake_cuda, "sync"):
        return fake_cuda.sync(t)
    elif hasattr(rc, "sync"):
        return rc.sync(t)
    else:
        print("  [WARN] 'sync' not found in fake_cuda or remote_client (skipping sync)")
        return t


rows = []
for batch in args.batch_sizes:
    print(f"\n######## Batch size {batch} ########\n")
    # Initialize data and model (fixed seed, so every batch size uses the same trees)
    torch.manual_seed(42)
    num_features = 10
    model = RandomForestRegressor(num_features=num_features, num_trees=5)

    x      = torch.randn(batch, num_features)
    target = torch.randn(batch, 1)
    loss_fn = nn.MSELoss()

    # ── 1. LOCAL execution (ground truth) ─────────────────────────────────────────
    print("=" * 60)
    print("  STEP 1: Local execution (ground truth)")
    print("=" * 60)

    with torch.no_grad():
        model(x)   # warm-up, not timed
    start_local = time.perf_counter()
    with torch.no_grad():
        local_output = model(x)
        local_loss   = loss_fn(local_output, target)
    end_local = time.perf_counter()
    local_duration_ms = (end_local - start_local) * 1000.0

    print(f"  Local output shape : {local_output.shape}")
    print(f"  Local loss         : {local_loss.item():.6f}")
    print(f"  Local output[0,:5] : {local_output[0,:5].tolist()}")
    print(f"  Local duration     : {local_duration_ms:.2f} ms")

    # ── 2. REMOTE execution ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  STEP 2: Remote execution via gRPC -> {args.host}:{args.port}")
    print("=" * 60)

    _CLIENT_REGISTRY.clear()   # forget tensor IDs of the previous batch size
    fake_cuda.enable(host=args.host, port=args.port)
    with torch.no_grad():
        model(x)   # warm-up, not timed or counted

    # Hook the gRPC stub to measure request/response network payload sizes
    instrument_grpc()
    NetworkMetrics.reset()

    start_remote = time.perf_counter()
    with torch.no_grad():
        remote_output = model(x)
        remote_loss   = loss_fn(remote_output, target)

        # Fetch actual data from server before disabling connection
        safe_sync(remote_output)
        safe_sync(remote_loss)
    end_remote = time.perf_counter()
    remote_duration_ms = (end_remote - start_remote) * 1000.0

    fake_cuda.disable()

    print(f"  Remote output shape: {remote_output.shape}")
    print(f"  Remote loss        : {remote_loss.item():.6f}")
    print(f"  Remote output[0,:5]: {remote_output[0,:5].tolist()}")
    print(f"  Remote duration    : {remote_duration_ms:.2f} ms")

    # ── 3. COMPARE & BENCHMARK ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  STEP 3: Comparison & Benchmarks")
    print("=" * 60)

    shape_match = (local_output.shape == remote_output.shape)
    max_diff    = (local_output - remote_output).abs().max().item()
    loss_diff   = abs(local_loss.item() - remote_loss.item())
    allclose    = torch.allclose(local_output, remote_output, atol=1e-5)

    print(f"  Shape match    : {'[PASS]' if shape_match else '[FAIL]'}  {local_output.shape} vs {remote_output.shape}")
    print(f"  Max elem diff  : {'[PASS]' if max_diff < 1e-5 else '[WARN]'}  {max_diff:.2e}")
    print(f"  Loss diff      : {'[PASS]' if loss_diff < 1e-5 else '[WARN]'}  {loss_diff:.2e}")
    print(f"  torch.allclose : {'[PASS]' if allclose else '[FAIL]'}")

    print("-" * 60)
    print(f"  Local speed    : {local_duration_ms:.2f} ms")
    print(f"  Remote speed   : {remote_duration_ms:.2f} ms (includes network latency)")
    if local_duration_ms > 0:
        overhead_ratio = remote_duration_ms / local_duration_ms
        print(f"  Slowdown ratio : {overhead_ratio:.2f}x")

    print(f"  Total Ops Sent : {NetworkMetrics.total_ops_sent}")
    print(f"  Time per op    : {remote_duration_ms / NetworkMetrics.total_ops_sent:.2f} ms")
    print(f"  Throughput     : {x.size(0) * 1000 / remote_duration_ms:.2f} samples/s")
    print(f"  Payload Sent   : {NetworkMetrics.total_bytes_sent:,} bytes ({NetworkMetrics.total_bytes_sent / 1024:.2f} KB)")
    print(f"  Payload Recv   : {NetworkMetrics.total_bytes_received:,} bytes ({NetworkMetrics.total_bytes_received / 1024:.2f} KB)")
    print(f"  Total Network  : {(NetworkMetrics.total_bytes_sent + NetworkMetrics.total_bytes_received) / 1024:.2f} KB")

    print("\n" + "=" * 60)
    if allclose:
        print("  [PASS] VALIDATION PASSED - remote execution is numerically identical!")
    else:
        print("  [WARN] Results differ - check max_diff for significance")
    print("=" * 60 + "\n")
    rows.append((batch, local_duration_ms, remote_duration_ms, NetworkMetrics.total_ops_sent, batch,
                 (NetworkMetrics.total_bytes_sent + NetworkMetrics.total_bytes_received) / 1024, allclose))

# ── Batch-size sweep summary ──────────────────────────────────────────────────
print("=" * 95)
print("  BATCH SIZE SWEEP")
print("=" * 95)
print(f"  {'Batch':>5} {'Local (ms)':>11} {'Remote (ms)':>12} {'Slowdown':>10} {'Ops':>7} {'ms/op':>8} {'Samples/s':>11} {'KB':>10}  Result")
for batch, local_t, remote_t, n_ops, samples, kb, ok in rows:
    print(f"  {batch:>5} {local_t:>11.2f} {remote_t:>12.2f} {remote_t / local_t:>9.2f}x {n_ops:>7} "
          f"{remote_t / n_ops:>8.2f} {samples * 1000 / remote_t:>11.2f} {kb:>10.2f}  {'PASS' if ok else 'FAIL'}")
print("=" * 95)
