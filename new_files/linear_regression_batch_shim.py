"""
Python version of linear_regression_batch_cricket.cu.

y = 2.5x + 1.3, 1,000 epochs, learning rate 0.001, seed 42, one gradient step on the full batch per
epoch, batch sizes 32 to 512. The weight update runs on the GPU; the Cricket program does it on the
client CPU. Data and starting weights are made as in examples/validate_linear_regression.py.

    python linear_regression_batch_shim.py --host SERVER_IP         through the shim, all batch sizes
    python linear_regression_batch_shim.py --host SERVER_IP 32      one batch size
    python linear_regression_batch_shim.py                          directly on this machine's GPU
"""
import copy, time
import torch
import torch.nn.functional as F
import shim_common as c

EPOCHS, LR = 1000, 0.001


def train(model, x, y):
    """Returns the final predictions and loss."""
    for _ in range(EPOCHS):
        F.mse_loss(model(x), y).backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-LR)
                p.grad = None
    with torch.no_grad():
        out = model(x)
        return out, F.mse_loss(out, y)


args = c.arguments()
place = c.backend(args)
for n in args.batch_sizes:
    torch.manual_seed(c.SEED)
    x = torch.rand(n, 1) * 10 - 5
    y = 2.5 * x + 1.3
    model = torch.nn.Linear(1, 1)
    reference = copy.deepcopy(model)
    py_out, py_loss = train(reference, x, y)

    place.fetch(place.upload(torch.zeros(1)))           # untimed: starts up CUDA
    place.ops = place.bytes = 0
    # Timed from before the upload until the results are back
    start = time.perf_counter()
    model, gx, gy = place.model(model), place.upload(x), place.upload(y)
    place.start()
    out, loss = train(model, gx, gy)
    out, loss, w, b = place.fetch(out, loss, model.weight, model.bias)
    ms = (time.perf_counter() - start) * 1000
    place.stop()
    ops, kb = place.ops, place.bytes / 1024

    loss_diff = c.largest(loss.item() - py_loss.item())
    max_diff = c.largest((out - py_out).numpy())
    c.report(f"Linear Regression - batch size {n}, {EPOCHS} epochs", place, [
        ("PyTorch CPU", f"y = {reference.weight.item():.4f}x + {reference.bias.item():.4f}, loss {py_loss.item():.6f}"),
        ("GPU", f"y = {w.item():.4f}x + {b.item():.4f}, loss {loss.item():.6f}"),
        ("GPU time", f"{ms:.2f} ms total, {ms / EPOCHS:.3f} ms per iteration"),
        ("GPU throughput", f"{n * EPOCHS * 1000 / ms:.2f} samples/s"),
        None,
        ("Loss diff", f"{loss_diff:.2e}"),
        ("Max elem diff", f"{max_diff:.2e}"),
        *c.network(place, ms, ops, kb, "total"),
    ], loss_diff < c.TOL and max_diff < c.TOL, "GPU training matches PyTorch on the CPU")
    del model, gx, gy, out, loss, w, b
    place.free_unused()
place.close()
