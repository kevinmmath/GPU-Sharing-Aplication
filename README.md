# GPU Sharing Application

A powerful, lightweight framework designed to enable remote GPU acceleration for PyTorch models. It allows a machine without a GPU (the client) to "borrow" the computational power of a remote machine with a GPU (the server) by intercepting and routing ATen operations over gRPC.

## 🚀 Overall Workflow

The project operates by creating a "virtual GPU" environment on the client machine. The workflow follows these steps:

1.  **Interception Activation**: The client initiates `fake_cuda.enable(host, port)`. This installs a `TorchDispatchMode` (the interceptor) into the PyTorch execution stack.
2.  **Op Capture**: Every time the model executes a PyTorch operation (ATen op), the interceptor captures the operation name and its operands (tensors and scalars).
3.  **Serialization**: Tensors are serialized into a highly efficient protobuf format. To avoid recursive dispatch calls, the system uses `ctypes` for direct memory access during serialization.
4.  **Remote Execution**: The operation and serialized data are sent via gRPC to the remote server.
5.  **Server-Side Computation**: The server receives the request, deserializes the tensors, resolves the operation using `torch.ops`, and executes it on its local GPU (CUDA).
6.  **Result Return**: The server serializes the result and sends it back to the client.
7.  **Client Integration**: The client receives the result and returns it to the calling application, which continues execution as if the operation happened locally.

---

## 🧠 Core Working Principles

### 1. Tensor Capture & Serialization
The heart of the system is the `GPUShareMode` in `fake_cuda/interceptor.py`. It utilizes PyTorch's `__torch_dispatch__` mechanism to intercept all operations.
-   **In-place Operations**: Specialized handling for operations like `add_` or `copy_` ensures that the original local tensor's memory is updated correctly using `ctypes.memmove` or remote ID mapping.
-   **Phase 2.5 Optimization**: To minimize bandwidth, the system implements a "Server Registry". Once a tensor is sent to the server, it is assigned a `remote_id`. Subsequent operations involving this tensor only send the ID instead of the full raw data.

### 2. Computation Engine
The computation occurs on the gRPC server (`GRPC_Network/server.py`). 
-   **Op Resolution**: The server maps string-based op names (e.g., `aten.mm.default`) back to executable functions via `torch.ops`.
-   **Device Management**: The server automatically detects the best available device (`cuda` or `cpu`). Tensors are moved to the target device before execution and the result is kept on the server unless the client explicitly requests a `sync`.

---

## 🧪 Test Cases & Validation

The project includes specific test cases to ensure reliability and performance.

### 1. Numerical Accuracy (`examples/validate.py`)
This script validates that remote execution produces results identical to local execution.
-   **Methodology**: A fixed seed is used to initialize a model and input. The model is run once locally (on CPU) and once remotely (via gRPC).
-   **Validation Metric**: It compares the `max_diff` (maximum element-wise difference) and the final `loss` value. A result is considered valid if `torch.allclose` returns `True` (typically within a `1e-5` tolerance).

### 2. Autograd Consistency (`examples/test_backward.py`)
Verifies that the autograd graph remains intact across the network.
-   **Goal**: Ensure that calling `.backward()` on a loss computed from remote operations correctly triggers the interception of backward ATen ops (e.g., `aten.threshold_backward`).
-   **Validation**: It checks if gradients (`weight.grad`) are successfully populated and have non-zero norms after the backward pass.

### 3. Latency & Performance
While not measured by a standalone benchmarking script, latency is validated through:
-   **Network Overhead**: Minimizing serialization time using `ctypes`.
-   **Data Transfer**: Reducing latency by implementing `remote_id` mapping (Phase 2.5), which eliminates redundant tensor transfers during training loops.
-   **Execution Speed**: The benefit is realized when the remote GPU computation time significantly outweighs the gRPC communication overhead (ideal for large models or heavy operators like matrix multiplications).

---

## 🛠️ Setup & Usage

### Server (GPU Machine)
```bash
cd GRPC_Network
python server.py
```

### Client (Local Machine)
```bash
# In your python script
import fake_cuda
fake_cuda.enable(host="SERVER_IP")

# Run your model normally
output = model(input)
```
