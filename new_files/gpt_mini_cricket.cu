/*
 * gpt_mini_cricket.cu
 * ===================
 * Training of a small GPT Transformer on Tiny Shakespeare, written by hand in CUDA
 * for running through Cricket.
 *
 * Character-level GPT: 4 layers, 4 heads, 128 dimensions, 64 characters of context,
 * no dropout. Cross-entropy loss and plain SGD, learning rate 0.1, 50 timed
 * iterations plus one warm-up, seed 42. The batches, starting weights and PyTorch
 * results come from gpt_mini_data.bin, which export_gpt_mini.py writes.
 *
 * Each iteration uploads the input and target characters, launches the kernels for
 * the forward pass, backward pass and SGD update, and downloads the loss.
 *
 * BUILD (the shared CUDA runtime is required, or Cricket cannot intercept it)
 *   nvcc -O2 -cudart=shared -o gpt_mini_cricket gpt_mini_cricket.cu
 *
 * RUN through Cricket (batch size 32, 64, 128, 256 or 512)
 *   REMOTE_GPU_ADDRESS=<server_ip> LD_PRELOAD=./cricket-client.so ./gpt_mini_cricket 32
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <linux/tcp.h>
#include <cuda_runtime.h>

#define LR      0.1f
#define EPS     1e-5f                    /* layer normalization epsilon */
#define BLOCK   256
#define VOCAB   65
#define T       64                       /* context length (a power of two) */
#define D       128                      /* model dimension (a power of two) */
#define HEADS   4
#define DH      (D / HEADS)
#define LAYERS  4
#define CHUNK   256                      /* long sums are added in chunks, for accuracy */
#define TOL     1e-5f

/* A "row" is one character of one sample: rows = batch * T. Activations are stored
 * as [row][channel], weights as [out][in], attention as [sample][head][t][j]. */

/* ── Embeddings and linear layers ─────────────────────────────────────────── */

/* Character embedding plus position embedding. One thread per value. */
__global__ void embed_forward(const int *ids, const float *tok, const float *pos, float *out, int rows)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D) return;
    int r = t / D, i = t % D;
    out[t] = tok[ids[r] * D + i] + pos[r % T * D + i];
}

/* Embedding gradients combined with the SGD update. tok and pos are adjacent. */
__global__ void embed_update(float *tok, const int *ids, const float *d, int rows, float lr)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (VOCAB + T) * D) return;
    int e = t / D, i = t % D;
    float g = 0.f;
    if (e < VOCAB) { for (int r = 0; r < rows; r++) if (ids[r] == e) g += d[r * D + i]; }
    else           { for (int r = e - VOCAB; r < rows; r += T) g += d[r * D + i]; }
    tok[t] -= lr * g;
}

/* out = in * W^T + b [+ residual]; gelu, if given, receives GELU(out). */
__global__ void linear_forward(const float *in, const float *W, const float *b, const float *residual,
                               float *out, float *gelu, int rows, int ci, int co)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * co) return;
    int r = t / co, o = t % co;
    float z = 0.f;
    for (int i = 0; i < ci; i++) z += in[r * ci + i] * W[o * ci + i];
    z += b[o];
    if (residual) z += residual[t];
    out[t] = z;
    if (gelu) gelu[t] = z * 0.5f * (1.f + erff(z * 0.70710678f));
}

/* din = d * W, times the GELU derivative at z if z is given. */
__global__ void linear_backward(const float *d, const float *W, const float *z, float *din,
                                int rows, int ci, int co)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * ci) return;
    int r = t / ci, i = t % ci;
    float g = 0.f;
    for (int o = 0; o < co; o++) g += d[r * co + o] * W[o * ci + i];
    if (z) {
        float v = z[t];
        g *= 0.5f * (1.f + erff(v * 0.70710678f)) + v * 0.39894228f * expf(-0.5f * v * v);
    }
    din[t] = g;
}

/* Weight and bias gradients combined with the SGD update; column ci is the bias. */
__global__ void linear_update(float *W, float *b, const float *in, const float *d,
                              int rows, int ci, int co, float lr)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= co * (ci + 1)) return;
    int o = t / (ci + 1), i = t % (ci + 1);
    float g = 0.f;
    for (int r0 = 0; r0 < rows; r0 += CHUNK) {
        float part = 0.f;
        for (int r = r0; r < r0 + CHUNK; r++) part += d[r * co + o] * (i < ci ? in[r * ci + i] : 1.f);
        g += part;
    }
    if (i < ci) W[o * ci + i] -= lr * g;
    else b[o] -= lr * g;
}

/* ── Layer normalization: one block per row, one thread per channel ───────── */

/* Sum (or maximum) of v over all threads of the block */
__device__ float block_reduce(float *part, float v, int want_max)
{
    int t = threadIdx.x;
    part[t] = v;
    __syncthreads();
    for (int h = blockDim.x / 2; h > 0; h >>= 1) {
        if (t < h) part[t] = want_max ? fmaxf(part[t], part[t + h]) : part[t] + part[t + h];
        __syncthreads();
    }
    float result = part[0];
    __syncthreads();
    return result;
}

/* norm = (x - mean) / std, out = norm * gamma + beta. gb holds gamma[D] then beta[D]. */
__global__ void ln_forward(const float *x, const float *gb, float *norm, float *invstd, float *out)
{
    __shared__ float part[D];
    int r = blockIdx.x, i = threadIdx.x;
    float v = x[r * D + i];
    v -= block_reduce(part, v, 0) / D;
    float inv = 1.f / sqrtf(block_reduce(part, v * v, 0) / D + EPS);
    v *= inv;
    norm[r * D + i] = v;
    out[r * D + i] = v * gb[i] + gb[D + i];
    if (i == 0) invstd[r] = inv;
}

/* Gradient of the input. add: add it to din (the residual connection's gradient). */
__global__ void ln_backward(const float *d, const float *gb, const float *norm, const float *invstd,
                            float *din, int add)
{
    __shared__ float part[D];
    int r = blockIdx.x, i = threadIdx.x;
    float g = d[r * D + i] * gb[i], v = norm[r * D + i];
    float mean = block_reduce(part, g, 0) / D, along = block_reduce(part, g * v, 0) / D;
    g = invstd[r] * (g - mean - v * along);
    din[r * D + i] = add ? din[r * D + i] + g : g;
}

/* Gradients of gamma and beta combined with the SGD update. */
__global__ void ln_update(float *gb, const float *norm, const float *d, int rows, float lr)
{
    int t = threadIdx.x, i = t % D;
    float g = 0.f;
    for (int r0 = 0; r0 < rows; r0 += CHUNK) {
        float part = 0.f;
        for (int r = r0; r < r0 + CHUNK; r++) part += d[r * D + i] * (t < D ? norm[r * D + i] : 1.f);
        g += part;
    }
    gb[t] -= lr * g;
}

/* ── Attention ────────────────────────────────────────────────────────────── */
/* qkv holds q[D], k[D], v[D] for each row; each head uses DH of the D channels. */

/* Scaled dot products, causal mask and softmax. One block per (sample, head, t),
 * one thread per attended position j. */
__global__ void attention_weights(const float *qkv, float *att)
{
    __shared__ float part[T];
    int row = blockIdx.x, t = row % T, h = row / T % HEADS, s = row / (T * HEADS), j = threadIdx.x;
    const float *q = qkv + (s * T + t) * 3 * D + h * DH;
    const float *k = qkv + (s * T + j) * 3 * D + D + h * DH;
    float score = 0.f;
    for (int e = 0; e < DH; e++) score += q[e] * k[e];
    score /= sqrtf((float)DH);
    float top = block_reduce(part, j <= t ? score : -INFINITY, 1);
    float p = j <= t ? expf(score - top) : 0.f;
    att[row * T + j] = p / block_reduce(part, p, 0);
}

/* Attention-weighted sum of v. One thread per (row, channel). */
__global__ void attention_mix(const float *att, const float *qkv, float *out, int rows)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows * D) return;
    int r = n / D, i = n % D, t = r % T, s = r / T, h = i / DH;
    const float *a = att + ((s * HEADS + h) * T + t) * T;
    float sum = 0.f;
    for (int j = 0; j <= t; j++) sum += a[j] * qkv[(s * T + j) * 3 * D + 2 * D + i];
    out[n] = sum;
}

/* Gradient of the scores (before the softmax), including the scaling. */
__global__ void attention_scores_backward(const float *d, const float *att, const float *qkv, float *ds)
{
    __shared__ float part[T];
    int row = blockIdx.x, t = row % T, h = row / T % HEADS, s = row / (T * HEADS), j = threadIdx.x;
    const float *dy = d + (s * T + t) * D + h * DH;
    const float *v = qkv + (s * T + j) * 3 * D + 2 * D + h * DH;
    float p = att[row * T + j], g = 0.f;
    if (j <= t) for (int e = 0; e < DH; e++) g += dy[e] * v[e];
    ds[row * T + j] = p * (g - block_reduce(part, p * g, 0)) / sqrtf((float)DH);
}

/* Gradients of q, k and v. One thread per (row, channel of qkv). */
__global__ void attention_qkv_backward(const float *d, const float *att, const float *ds,
                                       const float *qkv, float *dqkv, int rows)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows * 3 * D) return;
    int r = n / (3 * D), which = n % (3 * D) / D, i = n % D, t = r % T, s = r / T, h = i / DH;
    int head = (s * HEADS + h) * T * T;
    float g = 0.f;
    if (which == 0)
        for (int j = 0; j <= t; j++) g += ds[head + t * T + j] * qkv[(s * T + j) * 3 * D + D + i];
    else if (which == 1)
        for (int u = t; u < T; u++) g += ds[head + u * T + t] * qkv[(s * T + u) * 3 * D + i];
    else
        for (int u = t; u < T; u++) g += att[head + u * T + t] * d[(s * T + u) * D + i];
    dqkv[n] = g;
}

/* ── Loss ─────────────────────────────────────────────────────────────────── */

/* Softmax, cross-entropy of each row, and the gradient of the mean loss. */
__global__ void loss_and_gradient(const float *logits, const int *target, float *d, float *row_loss, int rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *z = logits + r * VOCAB;
    float top = z[0], sum = 0.f;
    for (int c = 1; c < VOCAB; c++) top = fmaxf(top, z[c]);
    for (int c = 0; c < VOCAB; c++) sum += expf(z[c] - top);
    for (int c = 0; c < VOCAB; c++)
        d[r * VOCAB + c] = (expf(z[c] - top) / sum - (c == target[r] ? 1.f : 0.f)) / rows;
    row_loss[r] = logf(sum) - (z[target[r]] - top);
}

/* Mean of the row losses. One block. */
__global__ void mean_loss(const float *row_loss, float *loss, int rows)
{
    __shared__ float part[BLOCK];
    float sum = 0.f;
    for (int r = threadIdx.x; r < rows; r += BLOCK) sum += row_loss[r];
    sum = block_reduce(part, sum, 0);
    if (threadIdx.x == 0) *loss = sum / rows;
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
static void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}
static void *allocated[128];
static int n_allocated = 0;
static float *gpu_alloc(size_t n)
{
    void *p = NULL;
    check(cudaMalloc(&p, n * 4), "cudaMalloc (is there enough GPU memory for this batch size?)");
    return (float *)(allocated[n_allocated++] = p);
}
/* Needed with Cricket: its server keeps running, so it would keep the memory. */
static void gpu_free_all(void)
{
    while (n_allocated > 0) cudaFree(allocated[--n_allocated]);
}
static void read_or_die(void *dst, size_t bytes, FILE *f)
{
    if (fread(dst, 1, bytes, f) != bytes) {
        fprintf(stderr, "gpt_mini_data.bin is incomplete. Run export_gpt_mini.py again.\n");
        exit(1);
    }
}
static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
/* Bytes this program has really sent and received over TCP, i.e. Cricket's
 * messages including their overhead (but not TCP/IP headers). */
static double tcp_bytes(void)
{
    double total = 0;
    for (int fd = 3; fd < 256; fd++) {
        struct tcp_info ti;
        socklen_t len = sizeof ti;
        memset(&ti, 0, sizeof ti);
        if (getsockopt(fd, IPPROTO_TCP, TCP_INFO, &ti, &len) == 0)
            total += (double)ti.tcpi_bytes_acked + (double)ti.tcpi_bytes_received;
    }
    return total;
}

/* ── Network ──────────────────────────────────────────────────────────────── */
static int rows, launches = 0;           /* batch * T; kernel launches so far */
static float *next_param;                /* weights on the GPU, in PyTorch's order */

struct linear_t { int ci, co; float *W, *b; };
struct norm_t   { float *gb, *norm, *invstd, *out; };
struct layer_t {
    norm_t ln1, ln2;
    linear_t qkv, proj, fc1, fc2;
    float *x_qkv, *att, *mix, *mid;      /* attention values; activations after attention */
    float *z, *gelu, *out;               /* feed-forward values; the layer's output */
};

static int blocks(long threads) { return (int)((threads + BLOCK - 1) / BLOCK); }

static linear_t make_linear(int ci, int co)
{
    linear_t l = {ci, co, next_param, next_param + ci * co};
    next_param += (ci + 1) * co;
    return l;
}
static norm_t make_norm(void)
{
    norm_t l = {next_param, gpu_alloc(rows * D), gpu_alloc(rows), gpu_alloc(rows * D)};
    next_param += 2 * D;
    return l;
}
static void forward(const linear_t *l, const float *in, const float *residual, float *out, float *gelu)
{
    linear_forward<<<blocks((long)rows * l->co), BLOCK>>>(in, l->W, l->b, residual, out, gelu, rows, l->ci, l->co);
    launches++;
}
/* d is the gradient of the layer's output, din receives that of its input. */
static void backward(const linear_t *l, const float *in, const float *z, const float *d, float *din)
{
    linear_backward<<<blocks((long)rows * l->ci), BLOCK>>>(d, l->W, z, din, rows, l->ci, l->co);
    linear_update<<<blocks(l->co * (l->ci + 1)), BLOCK>>>(l->W, l->b, in, d, rows, l->ci, l->co, LR);
    launches += 2;
}
static void forward(const norm_t *l, const float *x)
{
    ln_forward<<<rows, D>>>(x, l->gb, l->norm, l->invstd, l->out);
    launches++;
}
static void backward(const norm_t *l, const float *d, float *din, int add)
{
    ln_backward<<<rows, D>>>(d, l->gb, l->norm, l->invstd, din, add);
    ln_update<<<1, 2 * D>>>(l->gb, l->norm, d, rows, LR);
    launches += 2;
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 32;
    const char *preload = getenv("LD_PRELOAD");
    int via_cricket = preload && strstr(preload, "cricket-client");

    /* ── Load the data, starting weights and PyTorch results ──────────────── */
    FILE *f = fopen("gpt_mini_data.bin", "rb");
    if (!f) {
        fprintf(stderr, "gpt_mini_data.bin not found. Run export_gpt_mini.py first.\n");
        return 1;
    }
    char magic[8];
    int head_[4];                        /* samples, steps, batch sizes, parameters */
    read_or_die(magic, 8, f);
    read_or_die(head_, sizeof head_, f);
    if (memcmp(magic, "GPTMINI1", 8)) { fprintf(stderr, "Wrong data file\n"); return 1; }
    int samples = head_[0], steps = head_[1], iters = steps - 1, n_params = head_[3];
    float *weights = (float *)malloc(n_params * 4), *py_final = (float *)malloc(n_params * 4);
    float *py_loss = (float *)malloc(steps * 4), *loss = (float *)malloc(steps * 4);
    double *ms = (double *)malloc(steps * sizeof(double));
    unsigned char *chars = (unsigned char *)malloc(samples * (T + 1));
    read_or_die(weights, n_params * 4, f);
    read_or_die(chars, samples * (T + 1), f);
    int found = 0;
    for (int i = 0; i < head_[2] && !found; i++) {
        int bs;
        read_or_die(&bs, 4, f);
        read_or_die(py_loss, steps * 4, f);
        read_or_die(py_final, n_params * 4, f);
        found = bs == n;
    }
    fclose(f);
    if (!found) { fprintf(stderr, "Batch size must be 32, 64, 128, 256 or 512\n"); return 1; }
    rows = n * T;

    /* ── Build the network on the GPU (not timed) ─────────────────────────── */
    float *params = next_param = gpu_alloc(n_params);
    check(cudaMemcpy(params, weights, n_params * 4, cudaMemcpyHostToDevice), "weight upload");
    float *tok = params, *pos = tok + VOCAB * D;
    next_param = pos + T * D;
    int *ids = (int *)gpu_alloc(rows), *targets = (int *)gpu_alloc(rows);
    float *x0 = gpu_alloc(rows * D);
    layer_t net[LAYERS];
    for (int i = 0; i < LAYERS; i++) {
        layer_t *l = &net[i];
        l->ln1 = make_norm();
        l->qkv = make_linear(D, 3 * D);
        l->proj = make_linear(D, D);
        l->ln2 = make_norm();
        l->fc1 = make_linear(D, 4 * D);
        l->fc2 = make_linear(4 * D, D);
        l->x_qkv = gpu_alloc(rows * 3 * D);
        l->att = gpu_alloc(rows * HEADS * T);
        l->mix = gpu_alloc(rows * D);
        l->mid = gpu_alloc(rows * D);
        l->z = gpu_alloc(rows * 4 * D);
        l->gelu = gpu_alloc(rows * 4 * D);
        l->out = gpu_alloc(rows * D);
    }
    norm_t last = make_norm();
    linear_t head = make_linear(D, VOCAB);
    if (next_param - params != n_params) { fprintf(stderr, "Wrong number of parameters\n"); return 1; }
    float *logits = gpu_alloc(rows * VOCAB), *dlogits = gpu_alloc(rows * VOCAB);
    float *row_loss = gpu_alloc(rows), *dl = gpu_alloc(1);
    float *g = gpu_alloc(rows * D), *d1 = gpu_alloc(rows * D);        /* gradients */
    float *d3 = gpu_alloc(rows * 3 * D), *d4 = gpu_alloc(rows * 4 * D), *ds = gpu_alloc(rows * HEADS * T);

    /* ── Train ────────────────────────────────────────────────────────────── */
    int *x = (int *)malloc(rows * 4), *y = (int *)malloc(rows * 4);
    double net0 = tcp_bytes();
    for (int it = 0; it < steps; it++) {
        const unsigned char *src = chars + it * n * (T + 1);
        for (int r = 0; r < rows; r++) {
            x[r] = src[r / T * (T + 1) + r % T];
            y[r] = src[r / T * (T + 1) + r % T + 1];
        }

        double start = now_ms();
        check(cudaMemcpy(ids, x, rows * 4, cudaMemcpyHostToDevice), "input upload");
        check(cudaMemcpy(targets, y, rows * 4, cudaMemcpyHostToDevice), "target upload");

        /* Forward */
        embed_forward<<<blocks(rows * D), BLOCK>>>(ids, tok, pos, x0, rows);
        const float *in = x0;
        for (int i = 0; i < LAYERS; i++) {
            layer_t *l = &net[i];
            forward(&l->ln1, in);
            forward(&l->qkv, l->ln1.out, NULL, l->x_qkv, NULL);
            attention_weights<<<rows * HEADS, T>>>(l->x_qkv, l->att);
            attention_mix<<<blocks(rows * D), BLOCK>>>(l->att, l->x_qkv, l->mix, rows);
            launches += 2;
            forward(&l->proj, l->mix, in, l->mid, NULL);
            forward(&l->ln2, l->mid);
            forward(&l->fc1, l->ln2.out, NULL, l->z, l->gelu);
            forward(&l->fc2, l->gelu, l->mid, l->out, NULL);
            in = l->out;
        }
        forward(&last, in);
        forward(&head, last.out, NULL, logits, NULL);
        loss_and_gradient<<<blocks(rows), BLOCK>>>(logits, targets, dlogits, row_loss, rows);
        mean_loss<<<1, BLOCK>>>(row_loss, dl, rows);

        /* Backward and update; g is always the gradient of a layer's output */
        backward(&head, last.out, NULL, dlogits, d1);
        backward(&last, d1, g, 0);
        for (int i = LAYERS - 1; i >= 0; i--) {
            layer_t *l = &net[i];
            backward(&l->fc2, l->gelu, l->z, g, d4);
            backward(&l->fc1, l->ln2.out, NULL, d4, d1);
            backward(&l->ln2, d1, g, 1);
            backward(&l->proj, l->mix, NULL, g, d1);
            attention_scores_backward<<<rows * HEADS, T>>>(d1, l->att, l->x_qkv, ds);
            attention_qkv_backward<<<blocks((long)rows * 3 * D), BLOCK>>>(d1, l->att, ds, l->x_qkv, d3, rows);
            launches += 2;
            backward(&l->qkv, l->ln1.out, NULL, d3, d1);
            backward(&l->ln1, d1, g, 1);
        }
        embed_update<<<blocks((VOCAB + T) * D), BLOCK>>>(tok, ids, g, rows, LR);
        launches += 4;

        check(cudaMemcpy(&loss[it], dl, 4, cudaMemcpyDeviceToHost), "loss download");
        ms[it] = now_ms() - start;
    }
    double kb_iter = (tcp_bytes() - net0) / steps / 1024;
    /* Checked once here: Cricket would send a check per launch over the network. */
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpy(weights, params, n_params * 4, cudaMemcpyDeviceToHost), "weight download");
    gpu_free_all();

    /* ── Results (step 0 is the warm-up and is left out of the times) ─────── */
    double avg = 0, var = 0;
    for (int i = 1; i < steps; i++) avg += ms[i] / iters;
    for (int i = 1; i < steps; i++) var += (ms[i] - avg) * (ms[i] - avg) / (iters - 1);
    float loss_diff = 0.f, max_diff = 0.f;       /* !(d <= m) also catches NaN */
    for (int i = 0; i < steps; i++) {
        float d = fabsf(loss[i] - py_loss[i]);
        if (!(d <= loss_diff)) loss_diff = d;
    }
    for (int i = 0; i < n_params; i++) {
        float d = fabsf(weights[i] - py_final[i]);
        if (!(d <= max_diff)) max_diff = d;
    }
    int passed = loss_diff < TOL && max_diff < TOL;

    printf("============================================================\n");
    printf("  GPT-mini on Tiny Shakespeare - batch size %d, %d iterations (+ 1 warm-up)\n", n, iters);
    printf("  %s\n", via_cricket ? "Remote GPU via Cricket" : "LOCAL GPU, Cricket not loaded");
    printf("============================================================\n");
    printf("  PyTorch loss      : %.6f -> %.6f\n", py_loss[0], py_loss[steps - 1]);
    printf("  GPU loss          : %.6f -> %.6f\n", loss[0], loss[steps - 1]);
    printf("  GPU time          : %.2f +/- %.2f ms per iteration\n", avg, sqrt(var));
    printf("  GPU throughput    : %.2f samples/s (%.0f characters/s)\n", n * 1000 / avg, rows * 1000 / avg);
    printf("------------------------------------------------------------\n");
    printf("  Loss diff         : %.2e (vs PyTorch, largest of all steps)\n", loss_diff);
    printf("  Max elem diff     : %.2e (vs PyTorch, final weights)\n", max_diff);
    printf("  CUDA calls        : %d per iteration, %d of them kernel launches\n",
           launches / steps + 3, launches / steps);
    printf("  Array data        : %.2f KB per iteration\n", (rows * 8 + 4) / 1024.0);
    if (via_cricket)
        printf("  Network           : %.2f KB per iteration (measured)\n", kb_iter);
    printf("  %s\n", passed ? "[PASS] GPU training matches PyTorch"
                            : "[FAIL] results differ by more than 1e-05");
    printf("============================================================\n");
    return passed ? 0 : 1;
}
