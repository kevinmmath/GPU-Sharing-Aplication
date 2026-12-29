"""
Python version of gpt_mini_cricket.cu.

Character-level GPT on Tiny Shakespeare: 4 layers, 4 heads, 128 dimensions, 64 characters of context,
no dropout. Cross-entropy loss, plain SGD with learning rate 0.1, seed 42, batch sizes 32 to 512,
10 timed iterations plus one warm-up (the Cricket program: 50 plus one). Uses gpt_mini_data.bin if it is in this folder; otherwise it
makes its own batches and starting weights, which are not the ones the Cricket program used.

    python gpt_mini_shim.py --host SERVER_IP         through the shim, all batch sizes
    python gpt_mini_shim.py --host SERVER_IP 32      one batch size
    python gpt_mini_shim.py                          directly on this machine's GPU
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import shim_common as c

LR, BIN = 0.1, "gpt_mini_data.bin"
VOCAB, T, D, HEADS, LAYERS = 65, 64, 128, 4, 4
c.STEPS = 11                                 # 10 timed iterations plus one warm-up


class Layer(nn.Module):
    """Attention is written out: on a CPU client, PyTorch's built-in one dispatches a CPU-only operation."""
    def __init__(self):
        super().__init__()                              # same parameter order as the .bin file
        self.ln1, self.qkv, self.proj = nn.LayerNorm(D), nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ln2, self.fc1, self.fc2 = nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x, future):
        n = x.shape[0]
        q, k, v = (a.reshape(n, T, HEADS, D // HEADS).transpose(1, 2) for a in self.qkv(self.ln1(x)).split(D, dim=2))
        att = (q @ k.transpose(2, 3)) / (D // HEADS) ** 0.5
        att = att.masked_fill(future, float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(n, T, D))
        return x + self.fc2(nn.functional.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, D), nn.Embedding(T, D)
        self.layers = nn.ModuleList([Layer() for _ in range(LAYERS)])
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, VOCAB)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.register_buffer("future", torch.ones(T, T, dtype=torch.bool).triu(1))

    def forward(self, ids):
        x = self.tok(ids) + self.pos.weight
        for layer in self.layers:
            x = layer(x, self.future)
        return self.head(self.ln(x))


def load(batch):
    """Samples of T + 1 characters in training order, the model, and PyTorch's results if the file has them."""
    torch.manual_seed(c.SEED)
    model = GPT()
    if from_bin:
        f = c.BinFile(BIN, b"GPTMINI1", 4)
        samples, steps, sizes, n_params = f.head
        c.load_parameters(model, f.read("<f4", n_params))
        chars = f.read(np.uint8, samples * (T + 1)).reshape(-1, T + 1)
        for _ in range(sizes):
            size, losses, final = f.read("<i4", 1)[0], f.read("<f4", steps), f.read("<f4", n_params)
            if size == batch and steps != c.STEPS:      # the file's final weights are from a later step,
                return chars, model, None               # so the reference is computed here instead
            if size == batch:
                return chars, model, dict(losses=losses, weights=torch.from_numpy(final))
        raise SystemExit(f"Batch size {batch} is not in {BIN}")
    path = c.download("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
                      "tinyshakespeare.txt")
    text = np.fromfile(path, np.uint8)
    letters, text = np.unique(text, return_inverse=True)
    if len(letters) != VOCAB:
        raise SystemExit(f"Expected {VOCAB} different characters in {path}, found {len(letters)}")
    start = np.random.RandomState(c.SEED).randint(0, len(text) - T, c.STEPS * max(c.BATCH_SIZES))
    return text[start[:, None] + np.arange(T + 1)], model, None


args = c.arguments()
place = c.backend(args)
from_bin = c.has_bin(BIN)
for n in args.batch_sizes:
    chars, model, reference = load(n)

    def batches(i):
        part = torch.tensor(chars[i * n:(i + 1) * n], dtype=torch.int64)
        return part[:, :-1].contiguous(), part[:, 1:].contiguous()

    if reference is None:
        print(f"  Batch size {n}: computing the reference on the CPU ...", flush=True)
        reference = c.train(c.Direct("cpu"), copy.deepcopy(model), batches, LR)
    r = c.train(place, model, batches, LR)
    loss_diff = c.largest(np.subtract(r["losses"], reference["losses"]))
    max_diff = c.largest((r["weights"] - reference["weights"]).numpy())
    time_line, rate_line = c.timing(r["ms"], n)
    chars_s = n * T * 1000 / np.mean(r["ms"][1:])
    c.report(f"GPT-mini on Tiny Shakespeare - batch size {n}, {c.STEPS - 1} iterations (+ 1 warm-up)", place, [
        ("PyTorch CPU loss", f"{reference['losses'][0]:.6f} -> {reference['losses'][-1]:.6f}"),
        ("GPU loss", f"{r['losses'][0]:.6f} -> {r['losses'][-1]:.6f}"),
        time_line,
        (rate_line[0], f"{rate_line[1]} ({chars_s:.0f} characters/s)"),
        None,
        ("Loss diff", f"{loss_diff:.2e} (largest of all steps)"),
        ("Max elem diff", f"{max_diff:.2e} (final weights)"),
        *c.network(place, np.mean(r["ms"][1:]), r["ops"], r["kb"]),
    ], loss_diff < c.TOL and max_diff < c.TOL, "GPU training matches PyTorch on the CPU")
    del model
    place.free_unused()
place.close()
