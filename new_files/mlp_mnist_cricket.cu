/*
 * mlp_mnist_cricket.cu
 * ====================
 * CUDA version of validate_mlp_mnist.py, for running through Cricket.
 *
 * Same experiment: MLP 784-128-64-10 with ReLU, cross-entropy loss, SGD with
 * learning rate 0.1, 50 timed iterations plus one warm-up, seed 42. The batches,
 * the starting weights and the PyTorch results come from mlp_mnist_data.bin,
 * which export_mlp_mnist.py writes. Keep that file next to this program.
 *
 * Each iteration makes 12 CUDA calls: 2 uploads (images, labels), 9 kernel
 * launches and 1 download (the loss, which also waits for the GPU to finish).
 *
 * BUILD (the shared CUDA runtime is required, or Cricket cannot intercept it)
 *   nvcc -O2 -cudart=shared -o mlp_mnist_cricket mlp_mnist_cricket.cu
 *
 * RUN through Cricket (batch size 32, 64, 128, 256 or 512)
 *   REMOTE_GPU_ADDRESS=<server_ip> LD_PRELOAD=./cricket-client.so ./mlp_mnist_cricket 32
 *
 * RUN directly on a local GPU
 *   ./mlp_mnist_cricket 32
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
#define TOL     1e-5f
#define BLOCK   256
#define N_IN    784
#define N_H1    128
#define N_H2    64
#define N_OUT   10
#define N_CALLS_ITER    12
#define N_LAUNCHES_ITER 9

/* Weights are stored like model.parameters(): W1 b1 W2 b2 W3 b3, W[out][in] */
#define W1 0
#define B1 (W1 + N_H1 * N_IN)
#define W2 (B1 + N_H1)
#define B2 (W2 + N_H2 * N_H1)
#define W3 (B2 + N_H2)
#define B3 (W3 + N_OUT * N_H2)
#define N_PARAMS (B3 + N_OUT)

/* ── GPU kernels ──────────────────────────────────────────────────────────── */

/* out = in * W^T + b, with optional ReLU. One thread per (sample, output). */
__global__ void forward_layer(const float *in, const float *W, const float *b, float *out,
                              int batch, int n_in, int n_out, int relu)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= batch * n_out) return;
    int s = t / n_out, o = t % n_out;
    float sum = 0.f;
    for (int i = 0; i < n_in; i++) sum += in[s * n_in + i] * W[o * n_in + i];
    sum += b[o];
    out[t] = (relu && sum < 0.f) ? 0.f : sum;
}

/* Softmax, mean cross-entropy loss, and dLoss/dlogits. One block, one thread
 * per sample; the batch size must be a power of two, up to 512. */
__global__ void loss_and_gradient(const float *logits, const int *label, float *delta,
                                  float *loss, int batch)
{
    __shared__ float part[512];
    int s = threadIdx.x;
    const float *z = logits + s * N_OUT;
    float zmax = z[0], sum = 0.f;
    for (int c = 1; c < N_OUT; c++) zmax = fmaxf(zmax, z[c]);
    for (int c = 0; c < N_OUT; c++) sum += expf(z[c] - zmax);
    for (int c = 0; c < N_OUT; c++)
        delta[s * N_OUT + c] = (expf(z[c] - zmax) / sum - (c == label[s] ? 1.f : 0.f)) / batch;
    part[s] = logf(sum) - (z[label[s]] - zmax);
    __syncthreads();
    for (int k = batch / 2; k > 0; k >>= 1) {
        if (s < k) part[s] += part[s + k];
        __syncthreads();
    }
    if (s == 0) *loss = part[0] / batch;
}

/* Gradient of a hidden layer: (delta_next * W_next) where its ReLU was active. */
__global__ void backward_layer(const float *delta_next, const float *W_next, const float *act,
                               float *delta, int batch, int n, int n_next)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= batch * n) return;
    int s = t / n, i = t % n;
    float sum = 0.f;
    for (int o = 0; o < n_next; o++) sum += delta_next[s * n_next + o] * W_next[o * n + i];
    delta[t] = act[t] > 0.f ? sum : 0.f;
}

/* Weight and bias gradients combined with the SGD update. One thread per
 * parameter; column n_in is the bias. */
__global__ void update_layer(float *W, float *b, const float *in, const float *delta,
                             int batch, int n_in, int n_out, float lr)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_out * (n_in + 1)) return;
    int o = t / (n_in + 1), i = t % (n_in + 1);
    float g = 0.f;
    if (i < n_in) {
        for (int s = 0; s < batch; s++) g += delta[s * n_out + o] * in[s * n_in + i];
        W[o * n_in + i] -= lr * g;
    } else {
        for (int s = 0; s < batch; s++) g += delta[s * n_out + o];
        b[o] -= lr * g;
    }
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
static void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}
static float *gpu_alloc(size_t n)
{
    void *p = NULL;
    check(cudaMalloc(&p, n * 4), "cudaMalloc");
    return (float *)p;
}
static void read_or_die(void *dst, size_t bytes, FILE *f)
{
    if (fread(dst, 1, bytes, f) != bytes) {
        fprintf(stderr, "mlp_mnist_data.bin is incomplete. Run export_mlp_mnist.py again.\n");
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
static int blocks(int threads) { return (threads + BLOCK - 1) / BLOCK; }

int main(int argc, char **argv)
{
    int batch = argc > 1 ? atoi(argv[1]) : 32;
    const char *preload = getenv("LD_PRELOAD");
    int via_cricket = preload && strstr(preload, "cricket-client");

    /* ── Load the data, starting weights and PyTorch results ──────────────── */
    FILE *f = fopen("mlp_mnist_data.bin", "rb");
    if (!f) {
        fprintf(stderr, "mlp_mnist_data.bin not found. Run export_mlp_mnist.py first.\n");
        return 1;
    }
    char magic[8];
    int head[3];                                  /* samples, steps, batch sizes */
    read_or_die(magic, 8, f);
    read_or_die(head, sizeof head, f);
    if (memcmp(magic, "MLPMNIST", 8)) { fprintf(stderr, "Wrong data file\n"); return 1; }
    int samples = head[0], steps = head[1], iters = steps - 1;

    float *params   = (float *)malloc(N_PARAMS * 4);
    float *py_final = (float *)malloc(N_PARAMS * 4);
    float *py_loss  = (float *)malloc(steps * 4);
    float *loss     = (float *)malloc(steps * 4);
    double *ms      = (double *)malloc(steps * sizeof(double));
    unsigned char *img = (unsigned char *)malloc((size_t)samples * N_IN);
    unsigned char *lab = (unsigned char *)malloc(samples);
    read_or_die(params, N_PARAMS * 4, f);
    read_or_die(img, (size_t)samples * N_IN, f);
    read_or_die(lab, samples, f);
    int found = 0;
    for (int k = 0; k < head[2] && !found; k++) {
        int bs;
        read_or_die(&bs, 4, f);
        read_or_die(py_loss, steps * 4, f);
        read_or_die(py_final, N_PARAMS * 4, f);
        found = bs == batch;
    }
    fclose(f);
    if (!found) { fprintf(stderr, "Batch size must be 32, 64, 128, 256 or 512\n"); return 1; }

    /* Normalize before timing starts, as the Python script does */
    size_t n_pix = (size_t)steps * batch * N_IN;
    float *x = (float *)malloc(n_pix * 4);
    int *y = (int *)malloc((size_t)steps * batch * 4);
    for (size_t i = 0; i < n_pix; i++) x[i] = (float)((img[i] / 255.0 - 0.1307) / 0.3081);
    for (int i = 0; i < steps * batch; i++) y[i] = lab[i];

    /* ── Set up the GPU (not timed) ───────────────────────────────────────── */
    float *p  = gpu_alloc(N_PARAMS);
    float *dx = gpu_alloc(batch * N_IN);
    int   *dy = (int *)gpu_alloc(batch);
    float *a1 = gpu_alloc(batch * N_H1), *a2 = gpu_alloc(batch * N_H2), *a3 = gpu_alloc(batch * N_OUT);
    float *g1 = gpu_alloc(batch * N_H1), *g2 = gpu_alloc(batch * N_H2), *g3 = gpu_alloc(batch * N_OUT);
    float *dl = gpu_alloc(1);
    double net0 = tcp_bytes();
    check(cudaMemcpy(p, params, N_PARAMS * 4, cudaMemcpyHostToDevice), "weight upload");

    /* ── Train ────────────────────────────────────────────────────────────── */
    for (int it = 0; it < steps; it++) {
        double start = now_ms();
        check(cudaMemcpy(dx, x + (size_t)it * batch * N_IN, batch * N_IN * 4, cudaMemcpyHostToDevice), "image upload");
        check(cudaMemcpy(dy, y + it * batch, batch * 4, cudaMemcpyHostToDevice), "label upload");

        forward_layer<<<blocks(batch * N_H1), BLOCK>>>(dx, p + W1, p + B1, a1, batch, N_IN, N_H1, 1);
        forward_layer<<<blocks(batch * N_H2), BLOCK>>>(a1, p + W2, p + B2, a2, batch, N_H1, N_H2, 1);
        forward_layer<<<blocks(batch * N_OUT), BLOCK>>>(a2, p + W3, p + B3, a3, batch, N_H2, N_OUT, 0);
        loss_and_gradient<<<1, batch>>>(a3, dy, g3, dl, batch);
        backward_layer<<<blocks(batch * N_H2), BLOCK>>>(g3, p + W3, a2, g2, batch, N_H2, N_OUT);
        backward_layer<<<blocks(batch * N_H1), BLOCK>>>(g2, p + W2, a1, g1, batch, N_H1, N_H2);
        update_layer<<<blocks(N_OUT * (N_H2 + 1)), BLOCK>>>(p + W3, p + B3, a2, g3, batch, N_H2, N_OUT, LR);
        update_layer<<<blocks(N_H2 * (N_H1 + 1)), BLOCK>>>(p + W2, p + B2, a1, g2, batch, N_H1, N_H2, LR);
        update_layer<<<blocks(N_H1 * (N_IN + 1)), BLOCK>>>(p + W1, p + B1, dx, g1, batch, N_IN, N_H1, LR);

        check(cudaMemcpy(&loss[it], dl, 4, cudaMemcpyDeviceToHost), "loss download");
        ms[it] = now_ms() - start;
    }
    double kb_iter = (tcp_bytes() - net0) / steps / 1024;
    /* Checked once here: Cricket would send a check per launch over the network. */
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpy(params, p, N_PARAMS * 4, cudaMemcpyDeviceToHost), "weight download");
    cudaFree(p); cudaFree(dx); cudaFree(dy); cudaFree(dl);
    cudaFree(a1); cudaFree(a2); cudaFree(a3); cudaFree(g1); cudaFree(g2); cudaFree(g3);

    /* ── Results (step 0 is the warm-up and is left out of the times) ─────── */
    double mean = 0, var = 0;
    for (int i = 1; i < steps; i++) mean += ms[i] / iters;
    for (int i = 1; i < steps; i++) var += (ms[i] - mean) * (ms[i] - mean) / (iters - 1);
    float loss_diff = 0, max_diff = 0;            /* !(d <= m) also catches NaN */
    for (int i = 0; i < steps; i++) {
        float d = fabsf(loss[i] - py_loss[i]);
        if (!(d <= loss_diff)) loss_diff = d;
    }
    for (int i = 0; i < N_PARAMS; i++) {
        float d = fabsf(params[i] - py_final[i]);
        if (!(d <= max_diff)) max_diff = d;
    }
    int passed = loss_diff < TOL && max_diff < TOL;

    printf("============================================================\n");
    printf("  MLP on MNIST - batch size %d, %d iterations (+ 1 warm-up)\n", batch, iters);
    printf("  %s\n", via_cricket ? "Remote GPU via Cricket" : "LOCAL GPU, Cricket not loaded");
    printf("============================================================\n");
    printf("  PyTorch loss      : %.6f -> %.6f\n", py_loss[0], py_loss[steps - 1]);
    printf("  GPU loss          : %.6f -> %.6f\n", loss[0], loss[steps - 1]);
    printf("  GPU time          : %.2f +/- %.2f ms per iteration\n", mean, sqrt(var));
    printf("  GPU throughput    : %.2f samples/s\n", batch * 1000 / mean);
    printf("------------------------------------------------------------\n");
    printf("  Loss diff         : %.2e (vs PyTorch, largest of all steps)\n", loss_diff);
    printf("  Max elem diff     : %.2e (vs PyTorch, final weights)\n", max_diff);
    printf("  CUDA calls        : %d per iteration, %d of them kernel launches\n",
           N_CALLS_ITER, N_LAUNCHES_ITER);
    printf("  Array data        : %.2f KB per iteration\n", (batch * (N_IN + 1) * 4 + 4) / 1024.0);
    if (via_cricket)
        printf("  Network           : %.2f KB per iteration (measured)\n", kb_iter);
    printf("  %s\n", passed ? "[PASS] GPU training matches PyTorch"
                            : "[FAIL] results differ by more than 1e-05");
    printf("============================================================\n");
    return passed ? 0 : 1;
}
