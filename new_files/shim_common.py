"""
Shared parts of the *_shim.py programs: command line, shim connection, server, training loop, report.

Server (GPU machine):  python shim_common.py --serve [--port 50055]

Use this instead of GRPC_Network/server.py. It runs the same servicer, without gRPC's 4 MB message
limit (ResNet-18 weights and large batches exceed it) and with the device argument corrected.
The server has no authentication and unpickles its input: trusted networks only.
"""
import argparse, hashlib, logging, os, struct, sys, time, urllib.request, weakref

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "GRPC_Network")]

import grpc
import numpy as np
import torch
import torch.nn.functional as F

SEED, STEPS, TOL = 42, 51, 1e-5            # 50 timed iterations plus one warm-up (GPT and ResNet: 10)
BATCH_SIZES = [32, 64, 128, 256, 512]
FREE_BYTES = 256 * 2**20                   # free the server's memory whenever this much is no longer used
GRPC_OPTIONS = [("grpc.max_send_message_length", 2**30), ("grpc.max_receive_message_length", 2**30)]


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("batch_sizes", nargs="*", type=int, metavar="BATCH", help="32 64 128 256 512 (default: all)")
    p.add_argument("--host", help="GPU server to use through the shim; leave out to use this machine's GPU directly")
    p.add_argument("--port", default=50055, type=int)
    p.add_argument("--device", default="cuda", help="without --host: cuda, or cpu for a test")
    args = p.parse_args()
    args.batch_sizes = args.batch_sizes or BATCH_SIZES
    if set(args.batch_sizes) - set(BATCH_SIZES):
        p.error("batch size must be 32, 64, 128, 256 or 512")
    if not args.host and args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("PyTorch finds no CUDA GPU here. Use --host SERVER_IP to run on the server")
    return args


# ── Server ────────────────────────────────────────────────────────────────────

def serve(port):
    from concurrent import futures
    sys.argv = [sys.argv[0], str(port)]                 # server.py reads its port from argv
    import server as stock
    stock.log.setLevel(logging.ERROR)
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
            if request.remote_id == "info":
                gpu = f" ({torch.cuda.get_device_name(0)})" if stock.DEVICE == "cuda" else ""
                return stock.pb2.TensorData(dtype=f"{stock.DEVICE}{gpu}, PyTorch {torch.__version__}")
            return super().FetchTensor(request, context)

    srv = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    stock.pb2_grpc.add_GPUServiceServicer_to_server(Servicer(), srv)
    if not srv.add_insecure_port(f"0.0.0.0:{port}"):
        sys.exit(f"Port {port} is already in use")
    srv.start()
    print(f"[server] Device: {stock.DEVICE}  Listening on port {port}  (Ctrl-C to stop)", flush=True)
    if stock.DEVICE != "cuda":
        print("[server] WARNING: PyTorch finds no CUDA GPU, operations will run on the CPU", flush=True)
    try:
        srv.wait_for_termination()
    except KeyboardInterrupt:
        srv.stop(0)


# ── Where the work runs: directly on a device, or through the shim ────────────

class Direct:
    remote = False
    ops = bytes = 0

    def __init__(self, device):
        self.device = device
        self.name = f"{torch.cuda.get_device_name(device)}" if device.startswith("cuda") else device
        self.title = f"LOCAL {self.name}, shim not used"

    def model(self, m):
        return m.to(self.device)

    def upload(self, t):
        return t.to(self.device)

    def start(self): pass
    def stop(self): pass
    def free_unused(self): pass
    def close(self): pass

    def fetch(self, *tensors):
        return [t.detach().cpu() for t in tensors]


class Shim:
    """Connection to the GPU server. Operations run there between start() and stop()."""
    remote = True

    def __init__(self, host, port):
        import fake_cuda, rpc_utils
        import fake_cuda.remote_client as rc
        logging.getLogger("fake_cuda").setLevel(logging.ERROR)
        self.fc, self.rc, self.reg = fake_cuda, rc, rpc_utils._CLIENT_REGISTRY
        self.issued, self.unused_bytes, self.ops, self.bytes = set(), 0, 0, 0

        def drop(cdata, nbytes):
            self.reg.pop(cdata, None)
            self.unused_bytes += nbytes

        def make_shell(td, *_, **__):                   # drop the ID as soon as the client tensor dies,
            arr = np.empty(tuple(td.shape), rpc_utils._TORCH_TO_NP[td.dtype])     # so none is reused
            t = torch.from_numpy(arr)
            self.reg[t._cdata] = td.remote_id
            self.issued.add(td.remote_id)
            weakref.finalize(arr, drop, t._cdata, arr.nbytes).atexit = False
            return t
        rpc_utils.proto_to_tensor_normal = make_shell

        stock_call = rc.call_op

        def call_op(name, *a):                          # the shim would silently run a failed operation
            if self.unused_bytes > FREE_BYTES:          # locally on empty data, so stop instead
                self.free_unused()
            try:
                return stock_call(name, *a)
            except Exception as e:
                print(f"\n  [FAIL] {name} failed on the server: {e}", file=sys.stderr, flush=True)
                os._exit(1)
        rc.call_op = call_op

        try:
            rc.connect(host, port)
        except ConnectionError as e:
            sys.exit(f"{e}\nStart the server with: python new_files/shim_common.py --serve")
        rc._channel.close()                             # reopen without the 4 MB message limit
        rc._channel = grpc.insecure_channel(f"{host}:{port}", options=GRPC_OPTIONS)
        stub = self.stub = rc._stub = rc.pb2_grpc.GPUServiceStub(rc._channel)
        info = stub.FetchTensor(rc.pb2.FetchRequest(remote_id="info")).dtype
        if not info:
            sys.exit("The server runs GRPC_Network/server.py. Start it with: python new_files/shim_common.py --serve")
        self.title = f"Remote via the shim: {info}"
        self.measure_network(rpc_utils.pack_call)       # before counting starts, so it is in no result
        stub.ExecuteOp, stub.FetchTensor = self.count(stub.ExecuteOp, 1), self.count(stub.FetchTensor, 0)

    def measure_network(self, pack_call):
        """Round-trip time of an empty gRPC call, and effective bandwidth with an 8 MB tensor (medians)."""
        pb2, stub, clock = self.rc.pb2, self.stub, time.perf_counter
        rtt, up, down = [], [], []
        for _ in range(110):
            start = clock()
            stub.FreeTensor(pb2.FreeRequest(remote_id="probe"))
            rtt.append(clock() - start)
        rtt = np.array(rtt[10:])                        # the first calls and transfer are a warm-up
        self.rtt_ms, self.rtt_sd = float(np.median(rtt)) * 1000, float(rtt.std(ddof=1)) * 1000
        blob = torch.zeros(2 * 2**20)
        request = pack_call("aten.detach.default", (blob,), {}, pb2.TensorData, pb2.OpRequest)
        for _ in range(4):
            start = clock()
            response = stub.ExecuteOp(request)
            up.append(clock() - start)
            if response.error:
                sys.exit(f"Bandwidth test failed on the server: {response.error}")
            remote_id = response.tensors[0].remote_id
            start = clock()
            stub.FetchTensor(pb2.FetchRequest(remote_id=remote_id))
            down.append(clock() - start)
            stub.FreeTensor(pb2.FreeRequest(remote_id=remote_id))
        bits = blob.numel() * 32
        self.up_mbps, self.down_mbps = (bits / max(np.median(t[1:]) - np.median(rtt), 1e-9) / 1e6 for t in (up, down))

    def count(self, rpc, is_op):
        def call(request):
            response = rpc(request)
            self.ops += is_op
            self.bytes += request.ByteSize() + response.ByteSize()
            return response
        return call

    def upload(self, t):                                # send once and keep the ID, like .to("cuda")
        t = t.detach().clone() if not isinstance(t, torch.nn.Parameter) else t
        shell = self.rc.call_op("aten.detach.default", (t,), {})
        self.reg[t._cdata] = self.reg[shell._cdata]
        weakref.finalize(t, self.reg.pop, t._cdata, None).atexit = False
        return t

    def model(self, m):
        for p in m.parameters():
            self.upload(p)
        for module in m.modules():
            for name, b in list(module._buffers.items()):
                if b is not None:
                    module._buffers[name] = self.upload(b)
        return m

    def start(self):
        self.fc.interceptor.install()

    def stop(self):
        self.fc.interceptor.uninstall()

    def fetch(self, *tensors):
        return [self.fc.sync(t) for t in tensors]

    def free_unused(self):
        self.unused_bytes = 0
        dead = list(self.issued - set(self.reg.values()))
        for i in range(0, len(dead), 100):              # gRPC cancels calls if thousands are open at once
            for call in [self.stub.FreeTensor.future(self.rc.pb2.FreeRequest(remote_id=d)) for d in dead[i:i + 100]]:
                call.result()
        self.issued.difference_update(dead)

    def close(self):
        self.reg.clear()
        self.free_unused()
        self.rc.disconnect()


def backend(args):
    return Shim(args.host, args.port) if args.host else Direct(args.device)


# ── Data ──────────────────────────────────────────────────────────────────────

def download(url, name, md5=None):
    path = os.path.join(ROOT, "data", name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"  Downloading {url}", flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    if md5:
        with open(path, "rb") as f:
            if hashlib.md5(f.read()).hexdigest() != md5:
                sys.exit(f"Bad checksum: {path}. Delete it and run again.")
    return path


class BinFile:
    """Reader for the *_data.bin files that the Cricket programs use."""
    def __init__(self, name, magic, n_head):
        self.f = open(os.path.join(HERE, name), "rb")
        if self.f.read(8) != magic:
            sys.exit(f"Wrong data file: {name}")
        self.head = struct.unpack(f"<{n_head}i", self.f.read(4 * n_head))
        if self.head[1] < STEPS:
            sys.exit(f"{name} holds {self.head[1]} steps, at least {STEPS} are needed")

    def read(self, dtype, count):
        a = np.fromfile(self.f, dtype, count)
        if len(a) != count:
            sys.exit(f"{self.f.name} is incomplete. Create it again.")
        return a


def has_bin(name):
    found = os.path.exists(os.path.join(HERE, name))
    print(f"  Data: {name}, the same file the Cricket program reads" if found else
          f"  Data: {name} is not in this folder, so data and starting weights are made here (seed {SEED})", flush=True)
    return found


def load_parameters(model, flat):
    """Copy one long array into the model, in the order of model.parameters()."""
    params = list(model.parameters())
    if sum(p.numel() for p in params) != len(flat):
        sys.exit("Wrong number of parameters")
    with torch.no_grad():
        for p, part in zip(params, torch.from_numpy(flat.copy()).split([p.numel() for p in params])):
            p.copy_(part.view_as(p))


# ── Training: one SGD step per batch, the same code for every place it runs ───

def sgd_step(model, x, y, lr):
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.grad, alpha=-lr)
            p.grad = None
    return loss.detach()


def train(place, model, batches, lr, steps=None):
    """batches(i) gives batch i on the CPU. Each step is timed from the upload until the loss is back."""
    steps = steps or STEPS
    model = place.model(model)
    place.free_unused()
    place.ops = place.bytes = 0
    losses, ms = [], []
    for i in range(steps):
        x, y = batches(i)
        start = time.perf_counter()
        x, y = place.upload(x), place.upload(y)
        place.start()
        loss = sgd_step(model, x, y, lr)
        losses.append(place.fetch(loss)[0])             # waits until the GPU has finished
        ms.append((time.perf_counter() - start) * 1000)
        place.stop()
        losses[-1] = losses[-1].item()
        del x, y, loss
        place.free_unused()
    ops, kb = place.ops / steps, place.bytes / steps / 1024
    weights = [w.detach().cpu() for w in place.fetch(*model.parameters())]
    return dict(losses=losses, ms=ms, ops=ops, kb=kb, weights=torch.cat([w.reshape(-1) for w in weights]).clone())


def largest(diffs):
    return float(np.max(np.abs(np.asarray(diffs, dtype=np.float64))))        # np.max keeps a NaN


# ── Report, in the same layout as the Cricket programs ────────────────────────

def report(title, place, lines, passed, what):
    print("=" * 60 + f"\n  {title}\n  {place.title}\n" + "=" * 60)
    for line in lines:
        print("-" * 60 if line is None else f"  {line[0]:<18}: {line[1]}")
    print(f"  [PASS] {what}" if passed else "  [FAIL] results differ from PyTorch on the CPU")
    print("=" * 60 + "\n", flush=True)


def timing(ms, batch):
    """ms per iteration without the warm-up, then the throughput."""
    ms = np.array(ms[1:])
    return [("GPU time", f"{ms.mean():.2f} +/- {ms.std(ddof=1):.2f} ms per iteration"),
            ("GPU throughput", f"{batch * 1000 / ms.mean():.2f} samples/s")]


def network(place, ms, ops, kb, unit="per iteration"):
    """ms, ops and kb all belong to the same unit: one iteration, or the whole run."""
    if not place.remote:
        return []
    return [("Ops sent", f"{ops:.0f} {unit}"),
            ("Time per op", f"{ms / ops:.3f} ms"),
            ("Network", f"{kb:.2f} KB {unit} (gRPC messages)"),
            ("RTT", f"{place.rtt_ms:.3f} ms median, SD {place.rtt_sd:.3f} (100 empty gRPC calls)"),
            ("Bandwidth", f"{place.up_mbps:.1f} Mbps up, {place.down_mbps:.1f} Mbps down (effective, 8 MB)")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--serve", action="store_true", required=True)
    p.add_argument("--port", default=50055, type=int)
    serve(p.parse_args().port)
