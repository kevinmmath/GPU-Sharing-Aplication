"""
Split the shim's time per operation into stages, and check the latency model, Eq. (5).

  Server :  python examples/profile_ops.py --serve
  Client :  python examples/profile_ops.py --host SERVER_IP --link "Wi-Fi"
  Test   :  python examples/profile_ops.py --self-test          (one machine, not a paper result)

Each workload is run --runs times without GPU synchronization (gives T_remote) and --runs times
with torch.cuda.synchronize() after every operation (gives the stages). Server stages are timed
on the server and returned with the reply, so the two clocks are never compared.
The server has no authentication and unpickles its input: trusted networks only.
"""
import argparse, ast, copy, csv, logging, os, platform, socket, struct, subprocess, sys, threading, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "GRPC_Network")]

import grpc
import numpy as np
import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", default=50055, type=int)
parser.add_argument("--serve", action="store_true")
parser.add_argument("--quiet-server", action="store_true", help="with --serve: turn off the two log lines per op")
parser.add_argument("--self-test", action="store_true")
parser.add_argument("--runs", default=20, type=int)
parser.add_argument("--epochs", default=100, type=int, help="linear regression epochs (18 ops each)")
parser.add_argument("--link", default="not described")
args = parser.parse_args()

clock = time.perf_counter
OPTIONS = [("grpc.max_send_message_length", 2**29), ("grpc.max_receive_message_length", 2**29)]
STAGES = ["client serialization", "network + gRPC", "server deserialization", "server GPU execution",
          "server serialization", "server other (lookup, log)", "client deserialization",
          "client other (dispatch)", "final fetch"]


# ── Server ────────────────────────────────────────────────────────────────────

def serve():
    from concurrent import futures
    sys.argv = [sys.argv[0], str(args.port)]             # server.py reads its port from argv
    import server as stock
    if args.quiet_server:
        stock.log.setLevel(logging.ERROR)
    now = threading.local()

    def timed(fn, slot):
        def run(*a, **k):
            t0 = clock()
            result = fn(*a, **k)
            if slot < 2 and now.sync:                    # uploads and kernels are asynchronous on CUDA
                torch.cuda.synchronize()
            now.t[slot] += clock() - t0
            return result
        return run

    lookup = stock._lookup_op
    stock.unpack_call = timed(stock.unpack_call, 0)
    stock._lookup_op = lambda name: timed(lookup(name), 1)
    stock.pack_result = timed(stock.pack_result, 2)

    class Servicer(stock.GPUServicer):
        def ExecuteOp(self, request, context):
            t0 = clock()
            now.t = [0.0, 0.0, 0.0]
            now.sync = stock.DEVICE == "cuda" and ("sync", "1") in context.invocation_metadata()
            response = super().ExecuteOp(request, context)
            context.set_trailing_metadata((("t-bin", struct.pack("4d", *now.t, clock() - t0)),))
            return response

        def FreeTensor(self, request, context):
            if request.remote_id == "all":               # empty the registry between runs
                import rpc_utils
                rpc_utils._SERVER_REGISTRY.clear()
                return stock.pb2.FreeResponse(success=True)
            return super().FreeTensor(request, context)

        def FetchTensor(self, request, context):
            if request.remote_id == "info":
                gpu = f" ({torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda})" if stock.DEVICE == "cuda" else ""
                log = "off" if stock.log.level >= logging.ERROR else "on"
                return stock.pb2.TensorData(dtype=f"{stock.DEVICE}{gpu}, {versions()}, op log {log}")
            return super().FetchTensor(request, context)

    srv = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=OPTIONS)
    stock.pb2_grpc.add_GPUServiceServicer_to_server(Servicer(), srv)
    srv.add_insecure_port(f"{'127.0.0.1' if args.self_test else '0.0.0.0'}:{args.port}")
    srv.start()
    print(f"[server] Device : {stock.DEVICE}  Listening on port {args.port}", flush=True)
    srv.wait_for_termination()


def versions():
    return f"PyTorch {torch.__version__}, gRPC {grpc.__version__}, {platform.platform()}"


# ── Workloads: the same models and steps as the validate_*.py scripts ─────────

def models_from(script):
    """Take only the class definitions, because the script itself runs a benchmark when imported."""
    with open(os.path.join(ROOT, "examples", script), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    names = {"torch": torch, "nn": nn}
    exec(compile(tree, script, "exec"), names)
    return names


def forward_only(model):
    x, target = torch.randn(32, 10), torch.randn(32, 1)

    def step(_):
        with torch.no_grad():
            out = model(x)
            return out, nn.functional.mse_loss(out, target)
    return model, step


def random_forest():
    return forward_only(models_from("validate_randomforest.py")["RandomForestRegressor"](10, num_trees=5))


def xgboost():
    return forward_only(models_from("validate_xgboost.py")["XGBoostRegressor"](10, num_trees=10, learning_rate=0.3))


def linear_regression():
    x = torch.rand(32, 1) * 10 - 5
    y = 2.5 * x + 1.3

    def step(model):
        for _ in range(args.epochs):
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-0.001)
                    p.grad = None
        with torch.no_grad():
            return nn.functional.mse_loss(model(x), y), model.weight, model.bias
    return nn.Linear(1, 1), step


WORKLOADS = {"Random Forest": random_forest, "XGBoost": xgboost,
             f"Linear Regression ({args.epochs} epochs)": linear_regression}


# ── Client ────────────────────────────────────────────────────────────────────

class Client:
    def __init__(self):
        import fake_cuda, rpc_utils
        import fake_cuda.remote_client as rc
        logging.getLogger("fake_cuda").setLevel(logging.ERROR)
        self.fc, self.rc, self.u = fake_cuda, rc, rpc_utils
        rc.connect(args.host, args.port)
        rc._channel.close()                              # reopen without the 4 MB message limit
        rc._channel = grpc.insecure_channel(f"{args.host}:{args.port}", options=OPTIONS)
        self.stub = rc._stub = rc.pb2_grpc.GPUServiceStub(rc._channel)
        rc.call_op = self.call_op
        self.sync = False
        self.reset()

    def reset(self):
        self.ops = self.bytes = self.errors = 0
        self.t = dict.fromkeys(STAGES, 0.0)

    def call_op(self, name, a, k):                       # same three steps as remote_client.call_op
        t0 = clock()
        request = self.u.pack_call(name, a, k, self.rc.pb2.TensorData, self.rc.pb2.OpRequest)
        t1 = clock()
        response, call = self.stub.ExecuteOp.with_call(request, metadata=(("sync", "1"),) if self.sync else None)
        t2 = clock()
        if response.error:
            self.errors += 1
            raise RuntimeError(response.error)
        box = []
        worker = threading.Thread(target=lambda: box.append(self.u.unpack_result_normal(response)), daemon=True)
        worker.start()
        worker.join()
        t3 = clock()
        unpack, run, pack, total = struct.unpack("4d", dict(call.trailing_metadata())["t-bin"])
        for stage, dt in zip(STAGES, (t1 - t0, t2 - t1 - total, unpack, run, pack, total - unpack - run - pack, t3 - t2)):
            self.t[stage] += dt
        self.ops += 1
        self.bytes += request.ByteSize() + response.ByteSize()
        return box[0]

    def free(self, what="all"):
        return self.stub.FreeTensor(self.rc.pb2.FreeRequest(remote_id=what))

    def run(self, model, step, sync):
        """One remote run. Returns seconds, stages, op count, bytes and the outputs."""
        model = copy.deepcopy(model)
        self.u._CLIENT_REGISTRY.clear()
        self.free()
        self.reset()
        self.sync = sync
        t0 = clock()
        self.fc.interceptor.install()
        try:
            out = step(model)
            t1 = clock()
            for t in out:
                self.fc.sync(t)
            t2 = clock()
        finally:
            self.fc.interceptor.uninstall()
        self.bytes += sum(t.numel() * t.element_size() for t in out)
        self.t["final fetch"] = t2 - t1
        self.t["client other (dispatch)"] = (t2 - t0) - sum(self.t.values())
        return t2 - t0, dict(self.t), self.ops, self.bytes, [t.detach().clone() for t in out]


def measure_network(c):
    """TCP round trip, empty gRPC call, and upload bandwidth, all in seconds and bits per second."""
    tcp, rpc, up = [], [], []
    address = (socket.gethostbyname(args.host), args.port)
    for _ in range(100):                                 # a TCP connect takes one network round trip
        t0 = clock()
        socket.create_connection(address, timeout=5).close()
        tcp.append(clock() - t0)
    for _ in range(220):
        t0 = clock()
        c.free("probe")
        rpc.append(clock() - t0)
    rpc = rpc[20:]
    blob = torch.zeros(2 * 2**20)                        # 8 MB
    for _ in range(4):
        request = c.u.pack_call("aten.detach.default", (blob,), {}, c.rc.pb2.TensorData, c.rc.pb2.OpRequest)
        t0 = clock()
        _, call = c.stub.ExecuteOp.with_call(request)
        server = struct.unpack("4d", dict(call.trailing_metadata())["t-bin"])[3]
        up.append(blob.numel() * 32 / (clock() - t0 - server - np.median(rpc)))
        c.free()
    return np.array(tcp), np.array(rpc), float(np.median(up[1:]))


def client():
    c = Client()
    server = c.stub.FetchTensor(c.rc.pb2.FetchRequest(remote_id="info")).dtype
    if not server:
        sys.exit("The server is not running this script. Start it with: python examples/profile_ops.py --serve")
    tcp, rpc, W = measure_network(c)
    print("=" * 78)
    print(f"  Client    : {versions()}")
    print(f"  Server    : {server}")
    print(f"  Link      : {args.link}")
    for name, v in (("TCP RTT   ", tcp), ("gRPC RTT  ", rpc)):
        v = v * 1000
        print(f"  {name}: median {np.median(v):.3f} ms, mean {v.mean():.3f}, SD {v.std(ddof=1):.3f}, 95th percentile {np.percentile(v, 95):.3f}")
    print(f"  Bandwidth : {W / 1e6:.1f} Mbps upload (effective, 8 MB)")
    print("=" * 78)
    RTT = rpc.mean()                                     # the total adds up means, not medians

    stage_rows, model_rows = [], []
    for name, make in WORKLOADS.items():
        torch.manual_seed(42)
        model, step = make()
        expected = [t.detach() for t in step(copy.deepcopy(model))]
        first = c.run(model, step, False)[0]             # warm-up: reported, not used
        plain, prof = [], []
        for i in range(args.runs):                       # alternate, so that drift affects both alike
            plain.append(c.run(model, step, False))
            prof.append(c.run(model, step, True))
            print(f"\r  {name}: run {i + 1}/{args.runs}", end="", flush=True)
        diff = max(float((a - b).abs().max()) for r in plain + prof for a, b in zip(r[4], expected))
        ok = diff < 1e-5 and c.errors == 0
        N, D = prof[0][2], prof[0][3] * 8
        total = np.array([r[0] for r in plain]) * 1000
        dof = min(1, args.runs - 1)
        print(f"\r  {name}: {N} ops, {D / 8192:.2f} KB, max diff {diff:.1e} {'[PASS]' if ok else '[FAIL]'}")
        print(f"    T_remote           {total.mean():10.2f} +/- {total.std(ddof=dof):.2f} ms  "
              f"({total.mean() / N:.3f} ms per op; first run {first * 1000:.2f} ms)")
        per_op = np.array([[r[1][s] for s in STAGES] for r in prof]) * 1000 / N
        print(f"    {'Stage (ms per op)':<30}{'mean':>9}{'SD':>9}{'share':>9}")
        for s, col in zip(STAGES, per_op.T):
            print(f"    {s:<30}{col.mean():>9.3f}{col.std(ddof=dof):>9.3f}{100 * col.mean() / per_op.sum(1).mean():>8.1f}%")
            stage_rows.append([name, args.link, N, s, col.mean(), col.std(ddof=dof)])
        print(f"    {'sum (GPU synchronized)':<30}{per_op.sum(1).mean():>9.3f}{per_op.sum(1).std(ddof=dof):>9.3f}")

        m = dict(zip(STAGES, per_op.mean(0) * N))
        latency, transfer, compute = N * RTT * 1000, D / W * 1000, m["server GPU execution"]
        software = sum(m.values()) - m["network + gRPC"] - m["final fetch"] - compute
        eq5 = latency + transfer + compute
        measured = total.mean()
        print(f"    Eq. (5): N*RTT {latency:.2f} + D/W {transfer:.2f} + Tcompute {compute:.2f} = {eq5:.2f} ms, "
              f"error {100 * (eq5 - measured) / measured:+.1f}%")
        print(f"    With Tsoftware {software:.2f}: {eq5 + software:.2f} ms, error {100 * (eq5 + software - measured) / measured:+.1f}%\n")
        model_rows.append([name, args.link, N, D / 8, RTT * 1000, W / 1e6, latency, transfer, compute, software,
                           eq5, eq5 + software, measured, total.std(ddof=dof), first * 1000, diff, ok])
    c.free()
    c.rc.disconnect()

    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    tag = "".join(ch if ch.isalnum() else "_" for ch in args.link)
    for kind, head, rows in (
            ("stages", "workload,link,ops,stage,ms_per_op_mean,ms_per_op_sd", stage_rows),
            ("model", "workload,link,ops,bytes,grpc_rtt_ms_mean,bandwidth_mbps,n_rtt_ms,transfer_ms,compute_ms,software_ms,"
                      "eq5_ms,extended_ms,measured_ms_mean,measured_ms_sd,first_run_ms,max_diff,valid", model_rows)):
        path = os.path.join(out, f"profile_{kind}_{tag}.csv")
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([head.split(","), *rows])
        print(f"  Saved: {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    if args.serve:
        serve()
    elif args.self_test:
        args.host, args.link = "127.0.0.1", "loopback self-test"
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", "--self-test", "--port", str(args.port)]
                                 + ["--quiet-server"] * args.quiet_server, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        child.stdout.readline()                          # wait until it listens
        try:
            client()
        finally:
            child.terminate()
    else:
        client()
