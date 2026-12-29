"""
E3: train ResNet-18 (CIFAR-10) and a small transformer (AG News) locally and through the shim.

  One machine :  python examples/benchmark_e3.py --self-test
  Two machines:  python examples/benchmark_e3.py --serve                          (server)
                 python examples/benchmark_e3.py --host SERVER_IP --link "Wi-Fi"  (client)

Use --serve instead of GRPC_Network/server.py: it runs the same servicer with the fixes E3 needs.
The server has no authentication and unpickles its input: trusted networks only.
"""
import argparse, collections, csv, ctypes, hashlib, json, logging, os, pickle, platform
import re, subprocess, sys, tarfile, time, urllib.request, weakref

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "GRPC_Network")]

import grpc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", default=50055, type=int)
parser.add_argument("--serve", action="store_true")
parser.add_argument("--self-test", action="store_true")
parser.add_argument("--workload", choices=["all", "cnn", "transformer"], default="all")
parser.add_argument("--runs", default=10, type=int)
parser.add_argument("--iters", default=5, type=int, help="timed iterations per run (one warm-up is added)")
parser.add_argument("--batch-size", default=32, type=int)
parser.add_argument("--local-device", default="cpu", help="cpu or cuda")
parser.add_argument("--link", default="not described", help="network link, e.g. 'Gigabit Ethernet'")
parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
args = parser.parse_args()

SEED, VOCAB, SEQ_LEN = 42, 20000, 64
GRPC_OPTIONS = [("grpc.max_send_message_length", 2**29), ("grpc.max_receive_message_length", 2**29)]


# ── Server ────────────────────────────────────────────────────────────────────

def serve():
    from concurrent import futures
    sys.argv = [sys.argv[0], str(args.port)]            # server.py reads its port from argv
    import server as stock
    stock.log.setLevel(logging.CRITICAL)
    lookup = stock._lookup_op

    def lookup_fixed(name):
        op = lookup(name)

        def run(*a, **k):
            if k.get("device") is not None:             # the client asks for "cpu"
                k["device"] = torch.device(stock.DEVICE)
            try:
                return op(*a, **k)
            except RuntimeError:
                if name == "aten.view.default":         # non-contiguous here, contiguous on the client
                    return a[0].reshape(a[1])
                raise
        return run
    stock._lookup_op = lookup_fixed

    class Servicer(stock.GPUServicer):
        def FetchTensor(self, request, context):
            if request.remote_id == "info":             # lets the client record the server device
                return stock.pb2.TensorData(dtype=environment(stock.DEVICE))
            return super().FetchTensor(request, context)

    srv = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    stock.pb2_grpc.add_GPUServiceServicer_to_server(Servicer(), srv)
    srv.add_insecure_port(f"{'127.0.0.1' if args.self_test else '0.0.0.0'}:{args.port}")
    srv.start()
    print(f"[server] Device : {stock.DEVICE}  Listening on port {args.port}", flush=True)
    srv.wait_for_termination()


def environment(device):
    gpu = f" ({torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda})" if device == "cuda" else ""
    return f"{device}{gpu}, PyTorch {torch.__version__}, {platform.platform()}"


# ── Data ──────────────────────────────────────────────────────────────────────

def download(url, name):
    path = os.path.join(args.data_dir, name)
    if not os.path.exists(path):
        os.makedirs(args.data_dir, exist_ok=True)
        print(f"  Downloading {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def cifar10():
    path = os.path.join(args.data_dir, "data_batch_1")
    if not os.path.exists(path):
        with tarfile.open(download("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "cifar-10.tar.gz")) as t:
            data = t.extractfile("cifar-10-batches-py/data_batch_1").read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.md5(data).hexdigest() != "c99cafc152244af753f735de768cd75f":   # check before unpickling
        sys.exit(f"Bad checksum: {path}. Delete it and run again.")
    d = pickle.loads(data, encoding="bytes")
    mean = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(3, 1, 1)
    std = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(3, 1, 1)
    x = (d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255 - mean) / std
    return x, np.array(d[b"labels"])


def ag_news():
    path = download("https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
                    "ag_train.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = [(int(c) - 1, re.findall(r"[a-z0-9]+", f"{title} {body}".lower())) for c, title, body in csv.reader(f)]
    counts = collections.Counter(w for _, words in rows for w in words)
    vocab = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(VOCAB - 2))}   # 0 = pad, 1 = unknown
    x = np.zeros((len(rows), SEQ_LEN), np.int64)
    for i, (_, words) in enumerate(rows):
        ids = [vocab.get(w, 1) for w in words[:SEQ_LEN]]
        x[i, :len(ids)] = ids
    return x, np.array([c for c, _ in rows])


def batches(load):
    n = args.iters + 1
    x, y = load()
    idx = np.random.RandomState(SEED).permutation(len(x))[:n * args.batch_size].reshape(n, -1)
    return [(torch.from_numpy(x[i]), torch.from_numpy(y[i])) for i in idx]


# ── Models ────────────────────────────────────────────────────────────────────

def conv_bn(cin, cout, k, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a, self.b = conv_bn(cin, cout, 3, stride), conv_bn(cout, cout, 3, 1)
        self.short = conv_bn(cin, cout, 1, stride) if stride != 1 else nn.Identity()

    def forward(self, x):
        return F.relu(self.b(F.relu(self.a(x))) + self.short(x))


class ResNet18(nn.Module):
    """CIFAR variant: 3x3 stem, no max-pool."""
    def __init__(self):
        super().__init__()
        self.stem = conv_bn(3, 64, 3, 1)
        self.blocks = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1), Block(64, 128, 2), Block(128, 128, 1),
                                    Block(128, 256, 2), Block(256, 256, 1), Block(256, 512, 2), Block(512, 512, 1))
        self.fc = nn.Linear(512, 10)

    def forward(self, x):
        return self.fc(self.blocks(F.relu(self.stem(x))).mean(dim=(2, 3)))


class EncoderLayer(nn.Module):
    """Attention is written out: on a CPU client, PyTorch's built-in one dispatches a CPU-only op."""
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, pad):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        att = (q @ k.transpose(-2, -1)) / (d // self.heads) ** 0.5
        att = att.masked_fill(pad[:, None, None, :], float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


class Transformer(nn.Module):
    """2 layers, 4 heads, hidden size 128."""
    def __init__(self, dim=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, dim), nn.Parameter(torch.randn(1, SEQ_LEN, dim) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer(dim), EncoderLayer(dim)])
        self.norm, self.fc = nn.LayerNorm(dim), nn.Linear(dim, 4)
        nn.init.normal_(self.tok.weight, std=0.02)

    def forward(self, ids):
        pad = ids == 0
        x = self.tok(ids) + self.pos
        for layer in self.layers:
            x = layer(x, pad)
        keep = (~pad).unsqueeze(-1).to(x.dtype)
        return self.fc((self.norm(x) * keep).sum(1) / keep.sum(1))


# ── Shim client with the E3 fixes ─────────────────────────────────────────────

class Shim:
    def __init__(self):
        import fake_cuda, rpc_utils
        import fake_cuda.remote_client as rc
        logging.getLogger("fake_cuda").setLevel(logging.ERROR)
        self.fc, self.rc, self.reg = fake_cuda, rc, rpc_utils._CLIENT_REGISTRY
        self.issued, self.fallbacks = set(), 0
        self.ops = self.sent = self.received = 0

        def make_shell(td, *_, **__):                   # drop the ID as soon as the client tensor dies
            arr = np.empty(tuple(td.shape), rpc_utils._TORCH_TO_NP[td.dtype])
            t = torch.from_numpy(arr)
            self.reg[t._cdata] = td.remote_id
            self.issued.add(td.remote_id)
            weakref.finalize(arr, self.reg.pop, t._cdata, None).atexit = False
            return t
        rpc_utils.proto_to_tensor_normal = make_shell

        stock_call = self.stock_call = rc.call_op

        def call_op(name, *a):                          # after any error the shim runs the op locally on empty data
            try:
                return stock_call(name, *a)
            except Exception:
                self.fallbacks += not name.startswith("profiler.")      # profiler markers are harmless
                raise
        rc.call_op = call_op

        rc.connect(args.host, args.port)
        rc._channel.close()                             # reopen without the 4 MB message limit
        rc._channel = grpc.insecure_channel(f"{args.host}:{args.port}", options=GRPC_OPTIONS)
        self.stub = rc._stub = rc.pb2_grpc.GPUServiceStub(rc._channel)
        self.stub.ExecuteOp, self.stub.FetchTensor = self.count(self.stub.ExecuteOp), self.count(self.stub.FetchTensor)

    def count(self, rpc):
        def call(request):
            response = rpc(request)
            self.ops += 1
            self.sent += request.ByteSize()
            self.received += response.ByteSize()
            return response
        return call

    def fetch(self, remote_id):
        return self.stub.FetchTensor(self.rc.pb2.FetchRequest(remote_id=remote_id))

    def upload(self, t):                                # send once and keep the ID, like .to("cuda")
        self.reg[t._cdata] = self.reg[self.rc.call_op("aten.detach.default", (t,), {})._cdata]

    def free_unused(self):
        dead = self.issued - set(self.reg.values())
        for call in [self.stub.FreeTensor.future(self.rc.pb2.FreeRequest(remote_id=i)) for i in dead]:
            call.result()
        self.issued -= dead

    def close(self):
        self.reg.clear()
        self.free_unused()
        self.fc.disable()
        self.rc.call_op = self.stock_call


def measure_network():
    shim, blob, rtt, up, down = Shim(), torch.zeros(4 * 2**20), [], [], []      # 16 MB
    server = shim.fetch("info").dtype
    if not server:
        sys.exit("The server is not running this script. Start it with: python examples/benchmark_e3.py --serve")
    for _ in range(50):
        t0 = time.perf_counter()
        shim.stub.FreeTensor(shim.rc.pb2.FreeRequest(remote_id="probe"))
        rtt.append((time.perf_counter() - t0) * 1000)
    for _ in range(3):
        t0 = time.perf_counter()
        shim.upload(blob)
        t1 = time.perf_counter()
        shim.fetch(shim.reg.pop(blob._cdata))
        up.append(16 * 8.388608 / (t1 - t0))
        down.append(16 * 8.388608 / (time.perf_counter() - t1))
        shim.free_unused()
    shim.close()
    return dict(link=args.link, rtt_ms=float(np.median(rtt)), up_mbps=float(np.median(up)),
                down_mbps=float(np.median(down))), server


# ── Training (same code for local and remote) ─────────────────────────────────

def train(make, data, lr, shim=None, dtype=torch.float32):
    torch.manual_seed(SEED)
    device = "cpu" if shim else args.local_device
    model = make().to(device, dtype)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, foreach=False)
    state = [*model.parameters(), *model.buffers()]
    ms, losses, net = [], [], []
    if shim:
        for t in state:
            shim.upload(t)

    for x, y in data:
        x = x.to(dtype) if x.is_floating_point() else x
        if shim:
            shim.ops = shim.sent = shim.received = 0
        t0 = time.perf_counter()                        # timed: upload batch, forward, backward, step, read loss
        if shim:
            shim.upload(x), shim.upload(y)
            shim.fc.interceptor.install()
        else:
            x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if shim:
            shim.fc.sync(loss)
            shim.fc.interceptor.uninstall()
        losses.append(loss.item())
        if device == "cuda":
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
        del loss
        opt.zero_grad()
        if shim:
            net.append((shim.ops, shim.sent, shim.received))
            shim.reg.pop(x._cdata), shim.reg.pop(y._cdata)
            shim.free_unused()

    if shim:
        for t in state:
            shim.fc.sync(t)
    return dict(ms=float(np.mean(ms[1:])), losses=losses, net=net[-1] if net else None,
                state=[t.detach().cpu().double() for t in state])


def compare(make, data, lr, dtype=torch.float32):
    local, shim = train(make, data, lr, dtype=dtype), Shim()
    remote = train(make, data, lr, shim, dtype)
    shim.close()
    # np.max keeps a NaN, the built-in max can hide it
    diff = float(np.max([(a - b).abs().max().item() for a, b in zip(local.pop("state"), remote.pop("state"))]))
    loss_diff = float(np.max(np.abs(np.subtract(local["losses"], remote["losses"]))))
    return dict(local=local, remote=remote, diff=diff, loss_diff=loss_diff, fallbacks=shim.fallbacks)


# ── Main ──────────────────────────────────────────────────────────────────────

WORKLOADS = {"cnn": ("ResNet-18 / CIFAR-10", ResNet18, cifar10, 0.01),
             "transformer": ("Transformer / AG News", Transformer, ag_news, 0.01)}


def step(title):
    print("\n" + "=" * 60 + f"\n  {title}\n" + "=" * 60)


def benchmark():
    net, server = measure_network()
    client = environment(args.local_device)
    step("STEP 0: Configuration & network")
    print(f"  Runs           : {args.runs} x {args.iters} iterations (+ 1 warm-up, discarded)")
    print(f"  Training       : batch size {args.batch_size}, SGD lr=0.01 momentum=0.9, seed {SEED}")
    print(f"  Client / local : {client}")
    print(f"  Server         : {server}")
    print(f"  Link           : {net['link']}")
    print(f"  gRPC RTT       : {net['rtt_ms']:.3f} ms (median of 50)")
    print(f"  Bandwidth      : {net['up_mbps']:.0f} Mbps up, {net['down_mbps']:.0f} Mbps down (effective)")

    rows = []
    for key, (name, make, load, lr) in WORKLOADS.items():
        if args.workload not in ("all", key):
            continue
        data = batches(load)
        print(f"\n  Running {name}")
        check = compare(make, data, lr, torch.float64)  # float32 rounding grows during training; float64 shows real errors
        runs = []
        for i in range(args.runs):
            runs.append(compare(make, data, lr))
            print(f"  Run {i + 1:2d}/{args.runs}: local={runs[-1]['local']['ms']:.2f} ms  "
                  f"remote={runs[-1]['remote']['ms']:.2f} ms", flush=True)

        row = dict(workload=name)
        for i, side in enumerate(("local", "remote"), 1):
            ms = np.array([r[side]["ms"] for r in runs])
            dof = min(1, len(ms) - 1)                   # sample standard deviation
            rate, losses = args.batch_size * 1000 / ms, runs[0][side]["losses"]
            row.update({f"{side}_ms": [ms.mean(), ms.std(ddof=dof)], f"{side}_samples_s": [rate.mean(), rate.std(ddof=dof)]})
            step(f"STEP {i}: {side.capitalize()} execution - {name}")
            print(f"  Loss           : {losses[0]:.6f} -> {losses[-1]:.6f}")
            print(f"  Duration       : {ms.mean():.2f} +/- {ms.std(ddof=dof):.2f} ms per iteration")
            print(f"  Throughput     : {rate.mean():.2f} +/- {rate.std(ddof=dof):.2f} samples/s")

        ops, sent, received = runs[0]["remote"]["net"]
        fallbacks = check["fallbacks"] + sum(r["fallbacks"] for r in runs)
        valid = check["diff"] < 1e-5 and check["loss_diff"] < 1e-5 and fallbacks == 0
        row.update(ops=ops, sent_bytes=sent, recv_bytes=received, float64_diff=check["diff"],
                   float32_diff=float(np.max([r["diff"] for r in runs])), fallbacks=fallbacks, valid=valid)
        step(f"STEP 3: Comparison & Benchmarks - {name}")
        print(f"  Max elem diff  : {row['float64_diff']:.2e} in float64, {row['float32_diff']:.2e} in float32")
        print(f"  Fallbacks      : {fallbacks} ops ran locally instead of on the server")
        print(f"  Slowdown ratio : {row['remote_ms'][0] / row['local_ms'][0]:.2f}x")
        print(f"  Total Ops Sent : {ops} per iteration")
        print(f"  Payload Sent   : {sent / 1024:.2f} KB per iteration")
        print(f"  Payload Recv   : {received / 1024:.2f} KB per iteration")
        print("  [PASS] remote training matches local" if valid else "  [FAIL] remote training differs from local")
        rows.append(dict(row, runs=runs))

    print("\n" + "=" * 95 + f"\n  E3 SUMMARY ({args.runs} runs, link: {net['link']})\n" + "=" * 95)
    print(f"  {'Workload':<24} {'Local (samples/s)':<20} {'Remote (samples/s)':<20} {'Ops/iter':>8} {'KB/iter':>9}  Valid")
    for r in rows:
        local, remote = ("{:.2f} +/- {:.2f}".format(*r[f"{s}_samples_s"]) for s in ("local", "remote"))
        print(f"  {r['workload']:<24} {local:<20} {remote:<20} {r['ops']:>8} "
              f"{(r['sent_bytes'] + r['recv_bytes']) / 1024:>9.2f}  {'yes' if r['valid'] else 'NO'}")
    print("=" * 95)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "e3_results.json"), "w") as f:
        json.dump(dict(config=vars(args), client=client, server=server, network=net, results=rows), f, indent=2)
    print("  Saved: results/e3_results.json")


if __name__ == "__main__":
    if args.serve:
        serve()
    elif args.self_test:
        args.host, args.link = "127.0.0.1", "loopback (same machine, not a LAN result)"
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", "--self-test",
                                  "--port", str(args.port)], stdout=subprocess.PIPE)
        child.stdout.readline()                         # wait until it listens
        try:
            benchmark()
        finally:
            child.terminate()
    else:
        benchmark()
