"""
Python version of resnet18_cifar10_cricket.cu.

CIFAR version of ResNet-18 (3x3 first convolution, no max-pooling) with batch normalization,
cross-entropy loss, plain SGD with learning rate 0.01, no data augmentation, seed 42, batch sizes
32 to 512, 10 timed iterations plus one warm-up (the Cricket program: 50 plus one). Uses resnet18_cifar10_data.bin if it is in this
folder; otherwise it makes its own batches and starting weights, which are not the ones the Cricket
program used.

    python resnet18_cifar10_shim.py --host SERVER_IP         through the shim, all batch sizes
    python resnet18_cifar10_shim.py --host SERVER_IP 32      one batch size
    python resnet18_cifar10_shim.py                          directly on this machine's GPU
"""
import copy, math, pickle, tarfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import shim_common as c

LR, BIN = 0.01, "resnet18_cifar10_data.bin"
TOL_FORWARD, TOL_UPDATE = 1e-5, 1e-3
c.STEPS = 11                                 # 10 timed iterations plus one warm-up
MEAN = np.array([0.4914, 0.4822, 0.4465]).reshape(3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616]).reshape(3, 1, 1)


def conv_bn(ci, co, k, stride):
    return nn.Sequential(nn.Conv2d(ci, co, k, stride, k // 2, bias=False), nn.BatchNorm2d(co))


class Block(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()                              # same parameter order as the .bin file
        self.c1, self.c2 = conv_bn(ci, co, 3, stride), conv_bn(co, co, 3, 1)
        self.proj = conv_bn(ci, co, 1, stride) if ci != co else nn.Identity()

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))) + self.proj(x))


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = conv_bn(3, 64, 3, 1)
        self.blocks = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1), Block(64, 128, 2), Block(128, 128, 1),
                                    Block(128, 256, 2), Block(256, 256, 1), Block(256, 512, 2), Block(512, 512, 1))
        self.fc = nn.Linear(512, 10)

    def forward(self, x):
        return self.fc(self.blocks(F.relu(self.first(x))).mean(dim=(2, 3)))


def load(batch):
    """Images and labels in training order, the model, and PyTorch's losses if the file has them."""
    torch.manual_seed(c.SEED)
    model = ResNet18()
    if from_bin:
        f = c.BinFile(BIN, b"RESNET18", 4)
        samples, steps, sizes, n_params = f.head
        c.load_parameters(model, f.read("<f4", n_params))
        images, labels = f.read(np.uint8, samples * 3072).reshape(-1, 3, 32, 32), f.read(np.uint8, samples)
        for _ in range(sizes):
            size, losses = f.read("<i4", 1)[0], f.read("<f4", steps)
            if size == batch:
                return images, labels, model, dict(losses=losses[:c.STEPS])
        raise SystemExit(f"Batch size {batch} is not in {BIN}")
    path = c.download("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "cifar-10-python.tar.gz",
                      "c58f30108f718f92721af3b95e74349a")                    # checked before unpickling
    with tarfile.open(path) as t:
        parts = [pickle.loads(t.extractfile(f"cifar-10-batches-py/data_batch_{i}").read(), encoding="bytes")
                 for i in range(1, 6)]
    images = np.concatenate([p[b"data"] for p in parts]).reshape(-1, 3, 32, 32)
    labels = np.concatenate([p[b"labels"] for p in parts])
    order = np.random.RandomState(c.SEED).permutation(len(images))[:c.STEPS * max(c.BATCH_SIZES)]
    return images[order], labels[order], model, None


args = c.arguments()
place = c.backend(args)
from_bin = c.has_bin(BIN)
for n in args.batch_sizes:
    images, labels, model, reference = load(n)

    def batches(i):
        part = slice(i * n, (i + 1) * n)
        return (torch.tensor((images[part] / 255.0 - MEAN) / STD, dtype=torch.float32),
                torch.tensor(labels[part], dtype=torch.int64))

    # As in the Cricket program, step 1 checks the forward pass and step 2 every gradient and update.
    # Later losses are not compared, because rounding differences grow from step to step.
    reference = reference or c.train(c.Direct("cpu"), copy.deepcopy(model), batches, LR, steps=2)
    r = c.train(place, model, batches, LR)
    py, losses = reference["losses"], r["losses"]
    diff1, diff2 = abs(losses[0] - py[0]), abs(losses[1] - py[1])
    py_text = f"{py[0]:.6f} -> {py[-1]:.6f}" + (" (step 2)" if len(py) == 2 else "")
    c.report(f"ResNet-18 on CIFAR-10 - batch size {n}, {c.STEPS - 1} iterations (+ 1 warm-up)", place, [
        ("PyTorch CPU loss", py_text),
        ("GPU loss", f"{losses[0]:.6f} -> {losses[-1]:.6f}"),
        *c.timing(r["ms"], n),
        None,
        ("Loss diff, step 1", f"{diff1:.2e} (limit {TOL_FORWARD:.0e})"),
        ("Loss diff, step 2", f"{diff2:.2e} (limit {TOL_UPDATE:.0e})"),
        *c.network(place, np.mean(r["ms"][1:]), r["ops"], r["kb"]),
    ], diff1 < TOL_FORWARD and diff2 < TOL_UPDATE and math.isfinite(losses[-1]),
        "forward pass and training step match PyTorch on the CPU")
    del model
    place.free_unused()
place.close()
