/*
 * resnet18_cifar10_cricket.cu
 * ===========================
 * ResNet-18 training on CIFAR-10, written by hand in CUDA for running through Cricket.
 *
 * CIFAR version of ResNet-18 (3x3 first convolution, no max-pooling, 11.2 million
 * parameters) with batch normalization, cross-entropy loss and plain SGD, learning
 * rate 0.01, no data augmentation, 50 timed iterations plus one warm-up, seed 42.
 * The batches, starting weights and PyTorch losses come from
 * resnet18_cifar10_data.bin, which export_resnet18_cifar10.py writes.
 *
 * Each iteration uploads the images and labels, launches the kernels for the
 * forward pass, backward pass and SGD update, and downloads the loss.
 *
 * BUILD (the shared CUDA runtime is required, or Cricket cannot intercept it)
 *   nvcc -O2 -cudart=shared -o resnet18_cifar10_cricket resnet18_cifar10_cricket.cu
 *
 * RUN through Cricket (batch size 32, 64, 128, 256 or 512)
 *   REMOTE_GPU_ADDRESS=<server_ip> LD_PRELOAD=./cricket-client.so ./resnet18_cifar10_cricket 32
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

#define LR        0.01f
#define EPS       1e-5f                 /* batch normalization epsilon */
#define MOMENTUM  0.1f                  /* for the running mean and variance */
#define BLOCK     256
#define CLASSES   10
#define PIXELS    (3 * 32 * 32)
#define MAX_BATCH 512
#define TOL_FORWARD 1e-5f
#define TOL_UPDATE  1e-3f

/* Arrays are stored as in PyTorch: images [n][c][h][w], weights [out][in][k][k].
 * Feature maps are square: hi is the input height and width, ho the output's. */

/* ── Convolution ──────────────────────────────────────────────────────────── */

/* Every kernel first works out off[9], the position in the other feature map that
 * each of the (up to 3x3) weights applies to, or -1 where that is outside it. */

/* Sum of map * weight over all channels, for the positions in off. */
__device__ __forceinline__ float tap_sum(const float *map, int map_step, const float *w, int w_step,
                                         int channels, const int *off)
{
    float sum = 0.f;
    for (int c = 0; c < channels; c++, map += map_step, w += w_step)
        for (int i = 0; i < 9; i++)
            if (off[i] >= 0) sum += map[off[i]] * w[i];
    return sum;
}

/* Input positions used by the output at (y, x) */
__device__ __forceinline__ void input_positions(int *off, int y, int x, int hi, int k, int stride)
{
    for (int i = 0; i < 9; i++) {
        int ky = k == 3 ? i / 3 : 0, kx = k == 3 ? i % 3 : i;
        int iy = y * stride - k / 2 + ky, ix = x * stride - k / 2 + kx;
        off[i] = (kx < k && iy >= 0 && iy < hi && ix >= 0 && ix < hi) ? iy * hi + ix : -1;
    }
}

/* Forward. One thread per output value. */
__global__ void conv_forward(const float *in, const float *W, float *out,
                             int n, int ci, int hi, int co, int ho, int k, int stride)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * co * ho * ho) return;
    int x = t % ho, y = t / ho % ho, o = t / (ho * ho) % co, s = t / (ho * ho * co);
    int off[9];
    input_positions(off, y, x, hi, k, stride);
    out[t] = tap_sum(in + s * ci * hi * hi, hi * hi, W + o * ci * k * k, k * k, ci, off);
}

/* Gradient of the convolution's input. One thread per input value.
 * add: also add what din already holds. act: if given, apply its ReLU mask. */
__global__ void conv_backward(const float *d, const float *W, const float *act, float *din, int add,
                              int n, int ci, int hi, int co, int ho, int k, int stride)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * ci * hi * hi) return;
    int x = t % hi, y = t / hi % hi, c = t / (hi * hi) % ci, s = t / (hi * hi * ci);
    int off[9];                          /* output positions that used input (y, x) */
    for (int i = 0; i < 9; i++) {
        int ky = k == 3 ? i / 3 : 0, kx = k == 3 ? i % 3 : i;
        int py = y + k / 2 - ky, px = x + k / 2 - kx;
        int ok = kx < k && py >= 0 && px >= 0 && py % stride == 0 && px % stride == 0
                 && py / stride < ho && px / stride < ho;
        off[i] = ok ? py / stride * ho + px / stride : -1;
    }
    float sum = tap_sum(d + s * co * ho * ho, ho * ho, W + c * k * k, ci * k * k, co, off);
    if (add) sum += din[t];
    din[t] = (act && !(act[t] > 0.f)) ? 0.f : sum;
}

/* Weight gradient combined with the SGD update. One block per (out, in) channel
 * pair; its threads share the output positions of all samples. */
__global__ void conv_update(float *W, const float *in, const float *d,
                            int n, int ci, int hi, int co, int ho, int k, int stride, float lr)
{
    __shared__ float part[9][BLOCK];
    int t = threadIdx.x, o = blockIdx.x / ci, c = blockIdx.x % ci, hh = ho * ho;
    int s_step = hh < BLOCK ? BLOCK / hh : 1;
    float g[9];
    for (int i = 0; i < 9; i++) g[i] = 0.f;
    for (int r = t % hh; r < hh; r += BLOCK) {
        int off[9];
        input_positions(off, r / ho, r % ho, hi, k, stride);
        for (int s = t / hh; s < n; s += s_step) {
            float dv = d[(s * co + o) * hh + r];
            const float *map = in + (s * ci + c) * hi * hi;
            for (int i = 0; i < 9; i++)
                if (off[i] >= 0) g[i] += dv * map[off[i]];
        }
    }
    for (int i = 0; i < 9; i++) part[i][t] = g[i];
    __syncthreads();
    for (int h = BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) for (int i = 0; i < 9; i++) part[i][t] += part[i][t + h];
        __syncthreads();
    }
    if (t < k * k) W[(o * ci + c) * k * k + t] -= lr * part[t][0];
}

/* ── Batch normalization ──────────────────────────────────────────────────── */

/* Per-channel values kept between the forward and backward pass: st[row * c + channel] */
enum { MEAN, INVSTD, SCALE, D_MEAN, DX_MEAN, STAT_ROWS };

__device__ float block_sum(float *part, float v)
{
    int t = threadIdx.x;
    part[t] = v;
    __syncthreads();
    for (int h = BLOCK / 2; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    float sum = part[0];
    __syncthreads();
    return sum;
}

/* Mean and variance of each channel, and the running averages. One block per channel. */
__global__ void bn_statistics(const float *x, float *st, float *run, int n, int c, int h)
{
    __shared__ float part[BLOCK];
    int ch = blockIdx.x, hh = h * h, total = n * hh;
    float a = 0.f;
    for (int p = threadIdx.x; p < total; p += BLOCK) a += x[(p / hh * c + ch) * hh + p % hh];
    float mean = block_sum(part, a) / total;
    a = 0.f;
    for (int p = threadIdx.x; p < total; p += BLOCK) {
        float v = x[(p / hh * c + ch) * hh + p % hh] - mean;
        a += v * v;
    }
    float sq = block_sum(part, a);
    if (threadIdx.x == 0) {
        st[MEAN * c + ch] = mean;
        st[INVSTD * c + ch] = 1.f / sqrtf(sq / total + EPS);
        run[ch]     = (1 - MOMENTUM) * run[ch]     + MOMENTUM * mean;
        run[c + ch] = (1 - MOMENTUM) * run[c + ch] + MOMENTUM * sq / (total - 1);
    }
}

/* out = normalized x * gamma + beta, combined with the optional shortcut
 * addition and ReLU. gb holds gamma[c] then beta[c]. One thread per value. */
__global__ void bn_forward(const float *x, const float *st, const float *gb, const float *shortcut,
                           float *out, int n, int c, int h, int relu)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * c * h * h) return;
    int ch = t / (h * h) % c;
    float v = (x[t] - st[MEAN * c + ch]) * st[INVSTD * c + ch] * gb[ch] + gb[c + ch];
    if (shortcut) v += shortcut[t];
    out[t] = (relu && !(v > 0.f)) ? 0.f : v;
}

/* Sums needed for the input gradient, combined with the SGD update of gamma and
 * beta. One block per channel. */
__global__ void bn_update(const float *d, const float *x, float *st, float *gb,
                          int n, int c, int h, float lr)
{
    __shared__ float part[BLOCK];
    int ch = blockIdx.x, hh = h * h, total = n * hh;
    float mean = st[MEAN * c + ch], invstd = st[INVSTD * c + ch], a = 0.f, b = 0.f;
    for (int p = threadIdx.x; p < total; p += BLOCK) {
        int i = (p / hh * c + ch) * hh + p % hh;
        a += d[i];
        b += d[i] * ((x[i] - mean) * invstd);
    }
    a = block_sum(part, a);
    b = block_sum(part, b);
    if (threadIdx.x == 0) {
        st[SCALE * c + ch] = gb[ch] * invstd;
        st[D_MEAN * c + ch] = a / total;
        st[DX_MEAN * c + ch] = b / total;
        gb[ch]     -= lr * b;
        gb[c + ch] -= lr * a;
    }
}

/* Gradient of the batch normalization's input. One thread per value. */
__global__ void bn_backward(const float *d, const float *x, const float *st, float *dx,
                            int n, int c, int h)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * c * h * h) return;
    int ch = t / (h * h) % c;
    float xn = (x[t] - st[MEAN * c + ch]) * st[INVSTD * c + ch];
    dx[t] = st[SCALE * c + ch] * (d[t] - st[D_MEAN * c + ch] - xn * st[DX_MEAN * c + ch]);
}

/* Identity shortcut, backward: add its gradient and apply the previous ReLU's mask. */
__global__ void shortcut_backward(const float *d, const float *act, float *din, int size)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < size) din[t] = act[t] > 0.f ? din[t] + d[t] : 0.f;
}

/* ── Pooling, final layer and loss ────────────────────────────────────────── */

/* Average pooling combined with the fully connected layer's input. */
__global__ void pool_forward(const float *in, float *out, int n, int c, int h)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * c) return;
    float sum = 0.f;
    for (int i = 0; i < h * h; i++) sum += in[t * h * h + i];
    out[t] = sum / (h * h);
}

__global__ void fc_forward(const float *in, const float *W, const float *b, float *out, int n, int ci)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * CLASSES) return;
    int s = t / CLASSES, o = t % CLASSES;
    float sum = 0.f;
    for (int i = 0; i < ci; i++) sum += in[s * ci + i] * W[o * ci + i];
    out[t] = sum + b[o];
}

/* Softmax, mean cross-entropy loss and its gradient. One block, one thread per
 * sample; the batch size must be a power of two, up to 512. */
__global__ void loss_and_gradient(const float *logits, const int *label, float *d, float *loss, int n)
{
    __shared__ float part[MAX_BATCH];
    int s = threadIdx.x;
    const float *z = logits + s * CLASSES;
    float zmax = z[0], sum = 0.f;
    for (int c = 1; c < CLASSES; c++) zmax = fmaxf(zmax, z[c]);
    for (int c = 0; c < CLASSES; c++) sum += expf(z[c] - zmax);
    for (int c = 0; c < CLASSES; c++)
        d[s * CLASSES + c] = (expf(z[c] - zmax) / sum - (c == label[s] ? 1.f : 0.f)) / n;
    part[s] = logf(sum) - (z[label[s]] - zmax);
    __syncthreads();
    for (int k = n / 2; k > 0; k >>= 1) {
        if (s < k) part[s] += part[s + k];
        __syncthreads();
    }
    if (s == 0) *loss = part[0] / n;
}

/* Backward through the fully connected layer, the pooling and the last ReLU. */
__global__ void fc_pool_backward(const float *d, const float *W, const float *act, float *din,
                                 int n, int c, int h)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * c * h * h) return;
    int ch = t / (h * h) % c, s = t / (h * h * c);
    float sum = 0.f;
    for (int o = 0; o < CLASSES; o++) sum += d[s * CLASSES + o] * W[o * c + ch];
    din[t] = act[t] > 0.f ? sum / (h * h) : 0.f;
}

/* Weight and bias gradients combined with the SGD update; column ci is the bias. */
__global__ void fc_update(float *W, float *b, const float *in, const float *d, int n, int ci, float lr)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= CLASSES * (ci + 1)) return;
    int o = t / (ci + 1), i = t % (ci + 1);
    float g = 0.f;
    for (int s = 0; s < n; s++) g += d[s * CLASSES + o] * (i < ci ? in[s * ci + i] : 1.f);
    if (i < ci) W[o * ci + i] -= lr * g;
    else b[o] -= lr * g;
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
static void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}
static void *allocated[256];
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
        fprintf(stderr, "resnet18_cifar10_data.bin is incomplete. Create it again.\n");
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

/* A convolution with its batch normalization */
struct conv_t {
    int ci, hi, co, ho, k, stride;
    float *W, *gb;                      /* weights; gamma and beta */
    float *st, *run;                    /* batch statistics; running mean and variance */
    float *x;                           /* convolution output, kept for the backward pass */
};
/* A residual block; proj is used only where the shape changes */
struct block_t {
    conv_t c1, c2, proj;
    int has_proj;
    float *in, *mid, *out;              /* activations */
};

static int n, launches = 0;             /* batch size; kernel launches so far */
static float *params, *next_param;      /* all weights on the GPU, in PyTorch's order */

static int blocks(long threads) { return (int)((threads + BLOCK - 1) / BLOCK); }
static long out_size(const conv_t *c) { return (long)n * c->co * c->ho * c->ho; }
static long in_size(const conv_t *c)  { return (long)n * c->ci * c->hi * c->hi; }

static conv_t make_conv(int ci, int hi, int co, int k, int stride)
{
    conv_t c = {ci, hi, co, hi / stride, k, stride};
    c.W = next_param;
    c.gb = c.W + co * ci * k * k;
    next_param = c.gb + 2 * co;
    c.st = gpu_alloc(STAT_ROWS * co);
    c.run = gpu_alloc(2 * co);
    c.x = gpu_alloc(out_size(&c));
    float start[2 * 512];                /* running mean 0, running variance 1 */
    for (int i = 0; i < 2 * co; i++) start[i] = i < co ? 0.f : 1.f;
    check(cudaMemcpy(c.run, start, 2 * co * 4, cudaMemcpyHostToDevice), "upload");
    return c;
}

/* out = [ReLU] (batch norm(convolution(in)) [+ shortcut]) */
static void conv_bn_forward(conv_t *c, const float *in, const float *shortcut, float *out, int relu)
{
    conv_forward<<<blocks(out_size(c)), BLOCK>>>(in, c->W, c->x, n, c->ci, c->hi, c->co, c->ho, c->k, c->stride);
    bn_statistics<<<c->co, BLOCK>>>(c->x, c->st, c->run, n, c->co, c->ho);
    bn_forward<<<blocks(out_size(c)), BLOCK>>>(c->x, c->st, c->gb, shortcut, out, n, c->co, c->ho, relu);
    launches += 3;
}

/* d is the gradient after the batch norm. Writes the input gradient to din
 * (skipped if NULL) and updates the weights. tmp holds the gradient in between. */
static void conv_bn_backward(conv_t *c, const float *in, const float *d, float *tmp,
                             float *din, int add, const float *act)
{
    bn_update<<<c->co, BLOCK>>>(d, c->x, c->st, c->gb, n, c->co, c->ho, LR);
    bn_backward<<<blocks(out_size(c)), BLOCK>>>(d, c->x, c->st, tmp, n, c->co, c->ho);
    launches += 2;
    if (din) {
        conv_backward<<<blocks(in_size(c)), BLOCK>>>(tmp, c->W, act, din, add, n, c->ci, c->hi, c->co, c->ho, c->k, c->stride);
        launches++;
    }
    conv_update<<<c->co * c->ci, BLOCK>>>(c->W, in, tmp, n, c->ci, c->hi, c->co, c->ho, c->k, c->stride, LR);
    launches++;
}

int main(int argc, char **argv)
{
    n = argc > 1 ? atoi(argv[1]) : 32;
    const char *preload = getenv("LD_PRELOAD");
    int via_cricket = preload && strstr(preload, "cricket-client");

    /* ── Load the data, starting weights and PyTorch losses ───────────────── */
    FILE *f = fopen("resnet18_cifar10_data.bin", "rb");
    if (!f) {
        fprintf(stderr, "resnet18_cifar10_data.bin not found. Run export_resnet18_cifar10.py first.\n");
        return 1;
    }
    char magic[8];
    int head[4];                         /* samples, steps, batch sizes, parameters */
    read_or_die(magic, 8, f);
    read_or_die(head, sizeof head, f);
    if (memcmp(magic, "RESNET18", 8)) { fprintf(stderr, "Wrong data file\n"); return 1; }
    int samples = head[0], steps = head[1], iters = steps - 1, n_params = head[3];
    float *weights = (float *)malloc((size_t)n_params * 4);
    unsigned char *img = (unsigned char *)malloc((size_t)samples * PIXELS);
    unsigned char *lab = (unsigned char *)malloc(samples);
    float *py_loss = (float *)malloc(steps * 4), *loss = (float *)malloc(steps * 4);
    double *ms = (double *)malloc(steps * sizeof(double));
    read_or_die(weights, (size_t)n_params * 4, f);
    read_or_die(img, (size_t)samples * PIXELS, f);
    read_or_die(lab, samples, f);
    int found = 0;
    for (int i = 0; i < head[2] && !found; i++) {
        int bs;
        read_or_die(&bs, 4, f);
        read_or_die(py_loss, steps * 4, f);
        found = bs == n;
    }
    fclose(f);
    if (!found) { fprintf(stderr, "Batch size must be 32, 64, 128, 256 or 512\n"); return 1; }

    /* ── Build the network on the GPU (not timed) ─────────────────────────── */
    next_param = params = gpu_alloc(n_params);
    check(cudaMemcpy(params, weights, (size_t)n_params * 4, cudaMemcpyHostToDevice), "weight upload");
    float *images = gpu_alloc((size_t)n * PIXELS), *dl = gpu_alloc(1);
    int *labels = (int *)gpu_alloc(n);
    size_t biggest = (size_t)n * 64 * 32 * 32;
    float *g = gpu_alloc(biggest), *g_mid = gpu_alloc(biggest), *g_in = gpu_alloc(biggest);
    float *tmp = gpu_alloc(biggest);
    conv_t first = make_conv(3, 32, 64, 3, 1);
    float *a0 = gpu_alloc(out_size(&first)), *a = a0;
    block_t net[8];
    int c = 64, h = 32;
    for (int i = 0; i < 8; i++) {
        block_t *b = &net[i];
        int co = 64 << (i / 2), stride = (i % 2 == 0 && i > 0) ? 2 : 1;
        b->has_proj = co != c;
        b->c1 = make_conv(c, h, co, 3, stride);
        b->c2 = make_conv(co, h / stride, co, 3, 1);
        if (b->has_proj) b->proj = make_conv(c, h, co, 1, stride);
        b->in = a;
        b->mid = gpu_alloc(out_size(&b->c1));
        a = b->out = gpu_alloc(out_size(&b->c2));
        c = co;
        h /= stride;
    }
    float *pooled = gpu_alloc(n * c), *logits = gpu_alloc(n * CLASSES), *dz = gpu_alloc(n * CLASSES);
    float *fcW = next_param, *fcb = fcW + CLASSES * c;
    if (fcb + CLASSES - params != n_params) { fprintf(stderr, "Wrong number of parameters\n"); return 1; }

    /* ── Train ────────────────────────────────────────────────────────────── */
    const double mean[3] = {0.4914, 0.4822, 0.4465}, sd[3] = {0.2470, 0.2435, 0.2616};
    float *x = (float *)malloc((size_t)n * PIXELS * 4);
    int *y = (int *)malloc(n * 4);
    double net0 = tcp_bytes();
    for (int it = 0; it < steps; it++) {
        /* Prepare the batch before the timer starts */
        const unsigned char *src = img + (size_t)it * n * PIXELS;
        for (int i = 0; i < n * PIXELS; i++) {
            int ch = i % PIXELS / 1024;
            x[i] = (float)((src[i] / 255.0 - mean[ch]) / sd[ch]);
        }
        for (int i = 0; i < n; i++) y[i] = lab[it * n + i];

        double start = now_ms();
        check(cudaMemcpy(images, x, (size_t)n * PIXELS * 4, cudaMemcpyHostToDevice), "image upload");
        check(cudaMemcpy(labels, y, n * 4, cudaMemcpyHostToDevice), "label upload");

        /* Forward */
        conv_bn_forward(&first, images, NULL, a0, 1);
        for (int i = 0; i < 8; i++) {
            block_t *b = &net[i];
            const float *shortcut = b->in;
            conv_bn_forward(&b->c1, b->in, NULL, b->mid, 1);
            if (b->has_proj) {
                conv_bn_forward(&b->proj, b->in, NULL, tmp, 0);
                shortcut = tmp;
            }
            conv_bn_forward(&b->c2, b->mid, shortcut, b->out, 1);
        }
        pool_forward<<<blocks(n * c), BLOCK>>>(a, pooled, n, c, h);
        fc_forward<<<blocks(n * CLASSES), BLOCK>>>(pooled, fcW, fcb, logits, n, c);
        loss_and_gradient<<<1, n>>>(logits, labels, dz, dl, n);

        /* Backward and update; g is always the gradient at the end of a block */
        fc_pool_backward<<<blocks((long)n * c * h * h), BLOCK>>>(dz, fcW, a, g, n, c, h);
        fc_update<<<blocks(CLASSES * (c + 1)), BLOCK>>>(fcW, fcb, pooled, dz, n, c, LR);
        launches += 5;
        for (int i = 7; i >= 0; i--) {
            block_t *b = &net[i];
            conv_bn_backward(&b->c2, b->mid, g, tmp, g_mid, 0, b->mid);
            conv_bn_backward(&b->c1, b->in, g_mid, tmp, g_in, 0, NULL);
            if (b->has_proj) {
                conv_bn_backward(&b->proj, b->in, g, tmp, g_in, 1, b->in);
            } else {
                shortcut_backward<<<blocks(in_size(&b->c1)), BLOCK>>>(g, b->in, g_in, (int)in_size(&b->c1));
                launches++;
            }
            float *swap = g; g = g_in; g_in = swap;
        }
        conv_bn_backward(&first, images, g, tmp, NULL, 0, NULL);

        check(cudaMemcpy(&loss[it], dl, 4, cudaMemcpyDeviceToHost), "loss download");
        ms[it] = now_ms() - start;
    }
    double kb_iter = (tcp_bytes() - net0) / steps / 1024;
    /* Checked once here: Cricket would send a check per launch over the network. */
    check(cudaGetLastError(), "kernel launch");
    gpu_free_all();

    /* ── Results (step 0 is the warm-up and is left out of the times) ─────── */
    double avg = 0, var = 0;
    for (int i = 1; i < steps; i++) avg += ms[i] / iters;
    for (int i = 1; i < steps; i++) var += (ms[i] - avg) * (ms[i] - avg) / (iters - 1);
    /* Step 1 checks the forward pass; step 2 also depends on every gradient and
     * weight update of step 1. After that, rounding differences grow from step to
     * step in ResNet training (also between two PyTorch runs that round differently),
     * so the later losses are shown but not required to be equal. The step 2 limit is
     * wider for the same reason: at batch 32, PyTorch's own float32 result differs from
     * its float64 result by up to 9e-05, depending on its convolution algorithm. */
    float diff1 = fabsf(loss[0] - py_loss[0]), diff2 = fabsf(loss[1] - py_loss[1]);
    int passed = diff1 < TOL_FORWARD && diff2 < TOL_UPDATE && isfinite(loss[steps - 1]);

    printf("============================================================\n");
    printf("  ResNet-18 on CIFAR-10 - batch size %d, %d iterations (+ 1 warm-up)\n", n, iters);
    printf("  %s\n", via_cricket ? "Remote GPU via Cricket" : "LOCAL GPU, Cricket not loaded");
    printf("============================================================\n");
    printf("  PyTorch loss      : %.6f -> %.6f\n", py_loss[0], py_loss[steps - 1]);
    printf("  GPU loss          : %.6f -> %.6f\n", loss[0], loss[steps - 1]);
    printf("  GPU time          : %.2f +/- %.2f ms per iteration\n", avg, sqrt(var));
    printf("  GPU throughput    : %.2f samples/s\n", n * 1000 / avg);
    printf("------------------------------------------------------------\n");
    printf("  Loss diff, step 1 : %.2e (vs PyTorch, limit %.0e)\n", diff1, TOL_FORWARD);
    printf("  Loss diff, step 2 : %.2e (vs PyTorch, limit %.0e)\n", diff2, TOL_UPDATE);
    printf("  CUDA calls        : %d per iteration, %d of them kernel launches\n",
           launches / steps + 3, launches / steps);
    printf("  Array data        : %.2f KB per iteration\n", ((double)n * (PIXELS + 1) * 4 + 4) / 1024);
    if (via_cricket)
        printf("  Network           : %.2f KB per iteration (measured)\n", kb_iter);
    printf("  %s\n", passed ? "[PASS] forward pass and training step match PyTorch"
                            : "[FAIL] results differ from PyTorch");
    printf("============================================================\n");
    return passed ? 0 : 1;
}
