/*
 * linear_regression_batch_cricket.cu
 * ==================================
 * linear_regression_cricket.cu for batch sizes 32, 64, 128, 256 and 512.
 * CUDA version of validate_linear_regression.py: y = 2.5x + 1.3, 1,000 epochs,
 * learning rate 0.001, seed 42, one gradient step on the full batch per epoch.
 *
 * Each epoch makes 3 CUDA calls: launch gradient kernel, synchronize, copy the
 * two gradients back. The weight update runs on the client CPU.
 *
 * BUILD (needs linear_regression_batch_data.h in the same folder)
 *   nvcc -O2 -cudart=shared -o linear_regression_batch_cricket linear_regression_batch_cricket.cu
 *
 * RUN through Cricket
 *   REMOTE_GPU_ADDRESS=<server_ip> LD_PRELOAD=./cricket-client.so ./linear_regression_batch_cricket 32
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
#include "linear_regression_batch_data.h"

#define EPOCHS    1000
#define LR        0.001f
#define TOL       1e-5f
#define MAX_BATCH 512

/* ── GPU kernels: one block, one thread per sample (n is a power of two) ──── */

/* Forward pass, error, both MSE gradients and their sums, combined by hand. */
__global__ void gradient_kernel(const float *x, const float *y, float w, float b, float *grad, int n)
{
    __shared__ float sw[MAX_BATCH], sb[MAX_BATCH];
    int t = threadIdx.x;
    float err = (w * x[t] + b) - y[t];
    sw[t] = err * x[t];
    sb[t] = err;
    __syncthreads();
    for (int s = n / 2; s > 0; s >>= 1) {
        if (t < s) { sw[t] += sw[t + s]; sb[t] += sb[t + s]; }
        __syncthreads();
    }
    if (t == 0) {
        grad[0] = 2.f * sw[0] / n;
        grad[1] = 2.f * sb[0] / n;
    }
}

/* Final predictions in out[0..n-1], MSE loss in out[n] */
__global__ void evaluate_kernel(const float *x, const float *y, float w, float b, float *out, int n)
{
    __shared__ float se[MAX_BATCH];
    int t = threadIdx.x;
    float pred = w * x[t] + b, err = pred - y[t];
    out[t] = pred;
    se[t] = err * err;
    __syncthreads();
    for (int s = n / 2; s > 0; s >>= 1) {
        if (t < s) se[t] += se[t + s];
        __syncthreads();
    }
    if (t == 0) out[n] = se[0] / n;
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
static int n_calls = 0;                      /* CUDA calls in the timed section */

static void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}
static float *gpu_alloc(int n)
{
    void *p = NULL;
    check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
    n_calls++;
    return (float *)p;
}
static void copy(void *dst, const void *src, int n, cudaMemcpyKind kind)
{
    check(cudaMemcpy(dst, src, n * sizeof(float), kind), "cudaMemcpy");
    n_calls++;
}
static void sync_gpu(void)
{
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    n_calls++;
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

    /* Untimed: the first CUDA call also starts up the CUDA runtime. */
    void *warmup = NULL;
    check(cudaMalloc(&warmup, 4), "first CUDA call");
    check(cudaFree(warmup), "cudaFree");

    float w = d->w0, b = d->b0, grad[2], result[MAX_BATCH + 1];

    /* Timed from before allocation and upload until the results are back. */
    double net0 = tcp_bytes(), start = now_ms();
    float *d_x = gpu_alloc(n), *d_y = gpu_alloc(n), *d_grad = gpu_alloc(2), *d_out = gpu_alloc(n + 1);
    copy(d_x, d->x, n, cudaMemcpyHostToDevice);
    copy(d_y, d->y, n, cudaMemcpyHostToDevice);
    for (int e = 0; e < EPOCHS; e++) {
        gradient_kernel<<<1, n>>>(d_x, d_y, w, b, d_grad, n);
        n_calls++;
        sync_gpu();
        copy(grad, d_grad, 2, cudaMemcpyDeviceToHost);
        w -= LR * grad[0];
        b -= LR * grad[1];
    }
    evaluate_kernel<<<1, n>>>(d_x, d_y, w, b, d_out, n);
    n_calls++;
    sync_gpu();
    copy(result, d_out, n + 1, cudaMemcpyDeviceToHost);
    double ms = now_ms() - start, kb = (tcp_bytes() - net0) / 1024;

    /* Checked once here: Cricket would send a check per launch over the network. */
    check(cudaGetLastError(), "kernel launch");
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_grad); cudaFree(d_out);

    float loss_diff = fabsf(result[n] - d->py_loss), max_diff = 0.f;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(result[i] - d->py_out[i]);
        if (!(diff <= max_diff)) max_diff = diff;            /* also catches NaN */
    }
    int passed = loss_diff < TOL && max_diff < TOL;

    printf("============================================================\n");
    printf("  Linear Regression - batch size %d, %d epochs\n", n, EPOCHS);
    printf("  %s\n", via_cricket ? "Remote GPU via Cricket" : "LOCAL GPU, Cricket not loaded");
    printf("============================================================\n");
    printf("  PyTorch           : y = %.4fx + %.4f, loss %.6f\n", d->py_w, d->py_b, d->py_loss);
    printf("  GPU               : y = %.4fx + %.4f, loss %.6f\n", w, b, result[n]);
    printf("  GPU time          : %.2f ms total, %.3f ms per iteration\n", ms, ms / EPOCHS);
    printf("  GPU throughput    : %.2f samples/s\n", (double)n * EPOCHS * 1000 / ms);
    printf("------------------------------------------------------------\n");
    printf("  Loss diff         : %.2e (vs PyTorch)\n", loss_diff);
    printf("  Max elem diff     : %.2e (vs PyTorch)\n", max_diff);
    printf("  CUDA calls        : %d (3 per epoch), %d of them kernel launches\n", n_calls, EPOCHS + 1);
    if (via_cricket)
        printf("  Network           : %.2f KB total (measured)\n", kb);
    printf("  %s\n", passed ? "[PASS] GPU training matches PyTorch"
                            : "[FAIL] results differ by more than 1e-05");
    printf("============================================================\n");
    return passed ? 0 : 1;
}
