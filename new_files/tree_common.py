"""Shared by random_forest_batch_shim.py and xgboost_batch_shim.py: the trees and the measurement."""
import copy, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import shim_common as c

FEATURES = 10


class Tree(nn.Module):
    """Depth 3: 7 splits and 8 leaves, with random values as in examples/validate_*.py."""
    def __init__(self, leaf_scale):
        super().__init__()
        self.register_buffer("feature", torch.randint(0, FEATURES, (7,)))
        self.register_buffer("threshold", torch.randn(7))
        self.register_buffer("leaf", torch.randn(8) * leaf_scale)

    def forward(self, x):
        d = [x[:, self.feature[i]] <= self.threshold[i] for i in range(7)]
        n = [torch.where(d[3 + i], self.leaf[2 * i], self.leaf[2 * i + 1]) for i in range(4)]
        return torch.where(d[0], torch.where(d[1], n[0], n[1]), torch.where(d[2], n[2], n[3])).unsqueeze(1)


def run(name, make_model):
    """50 timed iterations plus a warm-up: upload x and y, forward pass, MSE loss, download both results."""
    args = c.arguments()
    place = c.backend(args)
    for n in args.batch_sizes:
        torch.manual_seed(c.SEED)
        model = make_model()
        x, y = torch.randn(n, FEATURES), torch.randn(n, 1)
        with torch.no_grad():
            py_out = model(x)
            py_loss = F.mse_loss(py_out, y)

        model = place.model(copy.deepcopy(model))       # the trees are uploaded once, not timed
        place.free_unused()
        place.ops = place.bytes = 0
        ms, loss_diffs, max_diffs = [], [], []
        for _ in range(c.STEPS):
            start = time.perf_counter()
            gx, gy = place.upload(x), place.upload(y)
            place.start()
            with torch.no_grad():
                out = model(gx)
                loss = F.mse_loss(out, gy)
                out, loss = place.fetch(out, loss)
            ms.append((time.perf_counter() - start) * 1000)
            place.stop()
            loss_diffs.append(loss.item() - py_loss.item())
            max_diffs.append(c.largest((out - py_out).numpy()))
            gpu_loss = loss.item()
            del gx, gy, out, loss
            place.free_unused()

        loss_diff, max_diff = c.largest(loss_diffs), c.largest(max_diffs)
        c.report(f"{name} - batch size {n}, {c.STEPS - 1} iterations (+ 1 warm-up)", place, [
            ("PyTorch CPU loss", f"{py_loss.item():.6f}"),
            ("GPU loss", f"{gpu_loss:.6f}"),
            *c.timing(ms, n),
            None,
            ("Loss diff", f"{loss_diff:.2e}"),
            ("Max elem diff", f"{max_diff:.2e}"),
            *c.network(place, sum(ms[1:]) / (c.STEPS - 1), place.ops / c.STEPS, place.bytes / c.STEPS / 1024),
        ], loss_diff < c.TOL and max_diff < c.TOL, "GPU results match PyTorch on the CPU")
        del model
        place.free_unused()
    place.close()
