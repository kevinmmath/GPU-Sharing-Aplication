/*
 * xgboost_batch_cricket.cu
 * ==================================
 * xgboost.cu for batch sizes 32, 64, 128, 256 and 512, for running through Cricket.
 * 10 trees of depth 3, 10 features, seed 42. Forward pass and MSE loss, no training.
 *
 * Runs 50 timed iterations plus one warm-up. The trees are uploaded once. Each
 * iteration makes 6 CUDA calls: 2 uploads (inputs, targets), 3 kernel launches
 * and 1 download (predictions and loss, which also waits for the GPU to finish).
 *
 * BUILD (needs xgboost_batch_data.h in the same folder)
 *   nvcc -O2 -cudart=shared -o xgboost_batch_cricket xgboost_batch_cricket.cu
 *
 * RUN through Cricket
 *   REMOTE_GPU_ADDRESS=<server_ip> LD_PRELOAD=./cricket-client.so ./xgboost_batch_cricket 32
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
#include "xgboost_batch_data.h"

#define TREES     10
#define FEATURES  10
#define SPLITS    7
#define LEAVES    8
#define BASE      0.0f
#define TREE_LR   0.3f
#define ITERS     50
#define TOL       1e-5f
#define MAX_BATCH 512

/* ── GPU kernels ──────────────────────────────────────────────────────────── */

/* One thread per (tree, sample): all lookups, comparisons and selections of a tree. */
__global__ void tree_forward(const float *x, const int *sf, const float *th, const float *lv,
                             float *tree_out, int n)
{
    int t = blockIdx.x, b = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= TREES || b >= n) return;
    const float *xb = x + b * FEATURES;
    const int   *s = sf + t * SPLITS;
    const float *h = th + t * SPLITS, *l = lv + t * LEAVES;
    int d0 = xb[s[0]] <= h[0], d1 = xb[s[1]] <= h[1], d2 = xb[s[2]] <= h[2];
    int d3 = xb[s[3]] <= h[3], d4 = xb[s[4]] <= h[4], d5 = xb[s[5]] <= h[5], d6 = xb[s[6]] <= h[6];
    float n3 = d3 ? l[0] : l[1], n4 = d4 ? l[2] : l[3], n5 = d5 ? l[4] : l[5], n6 = d6 ? l[6] : l[7];
    float n1 = d1 ? n3 : n4, n2 = d2 ? n5 : n6;
    tree_out[t * n + b] = d0 ? n1 : n2;
}

/* Prediction = base score + learning rate * sum of the trees. */
__global__ void combine_trees(const float *tree_out, float *out, int n)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    float s = BASE;
    for (int t = 0; t < TREES; t++) s += TREE_LR * tree_out[t * n + b];
    out[b] = s;
}

/* MSE loss, stored after the predictions in out[n]. One block with one thread
 * per sample, so it covers every batch size up to 512 (n is a power of two). */
__global__ void mse_loss(float *out, const float *y, int n)
{
    __shared__ float part[MAX_BATCH];
    int t = threadIdx.x;
    float d = out[t] - y[t];
    part[t] = d * d;
    __syncthreads();
    for (int k = n / 2; k > 0; k >>= 1) {
        if (t < k) part[t] += part[t + k];
        __syncthreads();
    }
    if (t == 0) out[n] = part[0] / n;
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
static void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}
static void *gpu_alloc(size_t n)
{
    void *p = NULL;
    check(cudaMalloc(&p, n * 4), "cudaMalloc");
    return p;
}
static void upload(void *dst, const void *src, size_t n)
{
    check(cudaMemcpy(dst, src, n * 4, cudaMemcpyHostToDevice), "upload");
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

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 32;
    const dataset *d = NULL;
    for (size_t i = 0; i < sizeof DATASETS / sizeof DATASETS[0]; i++)
        if (DATASETS[i].n == n) d = &DATASETS[i];
    if (!d) { fprintf(stderr, "Batch size must be 32, 64, 128, 256 or 512\n"); return 1; }

    const char *preload = getenv("LD_PRELOAD");
    int via_cricket = preload && strstr(preload, "cricket-client");

    /* ── Set up the GPU and upload the trees (not timed) ──────────────────── */
    float *d_x = (float *)gpu_alloc(n * FEATURES), *d_y = (float *)gpu_alloc(n);
    int   *d_sf = (int *)gpu_alloc(TREES * SPLITS);
    float *d_th = (float *)gpu_alloc(TREES * SPLITS), *d_lv = (float *)gpu_alloc(TREES * LEAVES);
    float *d_tree = (float *)gpu_alloc(TREES * n), *d_out = (float *)gpu_alloc(n + 1);
    upload(d_sf, SF, TREES * SPLITS);
    upload(d_th, TH, TREES * SPLITS);
    upload(d_lv, LV, TREES * LEAVES);

    /* ── Iterations: timed from the uploads until the results are back ────── */
    float result[MAX_BATCH + 1], loss_diff = 0.f, max_diff = 0.f;
    double ms[ITERS + 1], net0 = tcp_bytes();
    for (int it = 0; it <= ITERS; it++) {
        double start = now_ms();
        upload(d_x, d->x, n * FEATURES);
        upload(d_y, d->y, n);
        tree_forward<<<dim3(TREES, n / 32), 32>>>(d_x, d_sf, d_th, d_lv, d_tree, n);
        combine_trees<<<(n + 255) / 256, 256>>>(d_tree, d_out, n);
        mse_loss<<<1, n>>>(d_out, d_y, n);
        check(cudaMemcpy(result, d_out, (n + 1) * 4, cudaMemcpyDeviceToHost), "download");
        ms[it] = now_ms() - start;

        /* Compare every iteration with PyTorch; !(diff <= m) also catches NaN */
        float diff = fabsf(result[n] - d->py_loss);
        if (!(diff <= loss_diff)) loss_diff = diff;
        for (int i = 0; i < n; i++) {
            diff = fabsf(result[i] - d->py_out[i]);
            if (!(diff <= max_diff)) max_diff = diff;
        }
    }
    double kb = (tcp_bytes() - net0) / (ITERS + 1) / 1024;
    /* Checked once here: Cricket would send a check per launch over the network. */
    check(cudaGetLastError(), "kernel launch");
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_sf); cudaFree(d_th);
    cudaFree(d_lv); cudaFree(d_tree); cudaFree(d_out);

    /* ── Results (iteration 0 is the warm-up and is left out of the times) ── */
    double mean = 0, var = 0;
    for (int i = 1; i <= ITERS; i++) mean += ms[i] / ITERS;
    for (int i = 1; i <= ITERS; i++) var += (ms[i] - mean) * (ms[i] - mean) / (ITERS - 1);
    int passed = loss_diff < TOL && max_diff < TOL;

    printf("============================================================\n");
    printf("  XGBoost - batch size %d, %d iterations (+ 1 warm-up)\n", n, ITERS);
    printf("  %s\n", via_cricket ? "Remote GPU via Cricket" : "LOCAL GPU, Cricket not loaded");
    printf("============================================================\n");
    printf("  PyTorch loss      : %.6f\n", d->py_loss);
    printf("  GPU loss          : %.6f\n", result[n]);
    printf("  GPU time          : %.2f +/- %.2f ms per iteration\n", mean, sqrt(var));
    printf("  GPU throughput    : %.2f samples/s\n", n * 1000 / mean);
    printf("------------------------------------------------------------\n");
    printf("  Loss diff         : %.2e (vs PyTorch)\n", loss_diff);
    printf("  Max elem diff     : %.2e (vs PyTorch)\n", max_diff);
    printf("  CUDA calls        : 6 per iteration, 3 of them kernel launches\n");
    if (via_cricket)
        printf("  Network           : %.2f KB per iteration (measured)\n", kb);
    printf("  %s\n", passed ? "[PASS] GPU results match PyTorch"
                            : "[FAIL] results differ by more than 1e-05");
    printf("============================================================\n");
    return passed ? 0 : 1;
}
