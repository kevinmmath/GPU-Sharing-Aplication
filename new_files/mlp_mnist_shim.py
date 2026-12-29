"""
Python version of mlp_mnist_cricket.cu.

MLP 784-128-64-10 with ReLU on MNIST, cross-entropy loss, SGD with learning rate 0.1, seed 42,
batch sizes 32 to 512, 50 timed iterations plus one warm-up. Uses mlp_mnist_data.bin if it is in
this folder; otherwise the same data and weights as examples/validate_mlp_mnist.py.

    python mlp_mnist_shim.py --host SERVER_IP         through the shim, all batch sizes
    python mlp_mnist_shim.py --host SERVER_IP 32      one batch size
    python mlp_mnist_shim.py                          directly on this machine's GPU
"""
import copy, gzip
import numpy as np
import torch
import torch.nn as nn
import shim_common as c

LR, BIN = 0.1, "mlp_mnist_data.bin"


def make_model():
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))


def mnist(name, md5, offset):
    with open(c.download("https://ossci-datasets.s3.amazonaws.com/mnist/" + name, name, md5), "rb") as f:
        return np.frombuffer(gzip.decompress(f.read()), np.uint8, offset=offset)


def load(batch):
    """Images and labels in training order, the model, and PyTorch's results if the file has them."""
    if from_bin:
        f = c.BinFile(BIN, b"MLPMNIST", 3)
        samples, steps, sizes = f.head
        model = make_model()
        n_params = sum(p.numel() for p in model.parameters())
        c.load_parameters(model, f.read("<f4", n_params))
        images, labels = f.read(np.uint8, samples * 784).reshape(-1, 784), f.read(np.uint8, samples)
        for _ in range(sizes):
            size, losses, final = f.read("<i4", 1)[0], f.read("<f4", steps), f.read("<f4", n_params)
            if size == batch:
                return images, labels, model, dict(losses=losses, weights=torch.from_numpy(final))
        raise SystemExit(f"Batch size {batch} is not in {BIN}")
    torch.manual_seed(c.SEED)
    images = mnist("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", 16).reshape(-1, 784)
    labels = mnist("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", 8)
    order = torch.randperm(len(images))[:c.STEPS * batch].numpy()
    return images[order], labels[order], make_model(), None


args = c.arguments()
place = c.backend(args)
from_bin = c.has_bin(BIN)
for n in args.batch_sizes:
    images, labels, model, reference = load(n)

    def batches(i):
        part = slice(i * n, (i + 1) * n)
        return (torch.tensor((images[part] / 255.0 - 0.1307) / 0.3081, dtype=torch.float32),
                torch.tensor(labels[part], dtype=torch.int64))

    reference = reference or c.train(c.Direct("cpu"), copy.deepcopy(model), batches, LR)
    r = c.train(place, model, batches, LR)
    loss_diff = c.largest(np.subtract(r["losses"], reference["losses"]))
    max_diff = c.largest((r["weights"] - reference["weights"]).numpy())
    c.report(f"MLP on MNIST - batch size {n}, {c.STEPS - 1} iterations (+ 1 warm-up)", place, [
        ("PyTorch CPU loss", f"{reference['losses'][0]:.6f} -> {reference['losses'][-1]:.6f}"),
        ("GPU loss", f"{r['losses'][0]:.6f} -> {r['losses'][-1]:.6f}"),
        *c.timing(r["ms"], n),
        None,
        ("Loss diff", f"{loss_diff:.2e} (largest of all steps)"),
        ("Max elem diff", f"{max_diff:.2e} (final weights)"),
        *c.network(place, np.mean(r["ms"][1:]), r["ops"], r["kb"]),
    ], loss_diff < c.TOL and max_diff < c.TOL, "GPU training matches PyTorch on the CPU")
    del model
    place.free_unused()
place.close()
