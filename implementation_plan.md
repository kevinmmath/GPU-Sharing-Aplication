# ML Training Demo — Train on Server, Return Model File to Client

## Goal

Add a **demo workflow** where the **client** triggers training of a machine learning model (Linear Regression / Random Forest) on a **dataset that lives on the server**. After training completes, the **trained model file** (`.pkl`, `.pt`, or `.joblib`) is transferred back to the client — **not** the prediction results, but the actual serialized model artifact.

---

## Background & Current Architecture

The existing project intercepts individual **ATen ops** via `__torch_dispatch__` and sends each one over gRPC to the server for execution. This is ideal for deep learning forward/backward passes but has critical limitations for scikit-learn style models:

| Aspect | Current System (ATen op interception) | Needed for this Demo |
|---|---|---|
| Framework | PyTorch ATen ops only | scikit-learn (Linear Regression, Random Forest) — these are **not** PyTorch ops |
| Granularity | One gRPC call per ATen op | One gRPC call for the entire training job |
| Data location | Tensors sent from client → server per op | Dataset already on server, no need to send |
| Result | Tensor results sent back per op | Entire serialized model file sent back |

> [!IMPORTANT]
> **scikit-learn does NOT use PyTorch ATen ops.** `LinearRegression.fit()` and `RandomForestRegressor.fit()` use NumPy/SciPy internally, so the existing `fake_cuda` interceptor **cannot** intercept and route these operations. We need a **new, higher-level RPC** for "train this model on your local data and send me back the file."

---

## Feasibility: Returning a Model File over gRPC

### ✅ Fully Feasible — Here's Why

gRPC supports `bytes` fields in protobuf messages, and the existing project already uses this pattern heavily:

- [gpu_service.proto](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/gpu_service.proto) already uses `bytes raw_data` for tensor data and `bytes args_pkl` for serialized arguments
- The existing `pack_result` / `unpack_result_normal` in [rpc_utils.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/rpc_utils.py) serialize full objects via `pickle.dumps()`

**Model file sizes are small:**
| Model | Typical `.pkl` size |
|---|---|
| LinearRegression (10 features) | ~1-5 KB |
| RandomForest (100 trees, 10 features) | ~1-10 MB |
| PyTorch nn.Sequential (small) | ~50-500 KB |

gRPC's default max message size is **4 MB**, configurable up to **~2 GB**. All our model files fit comfortably.

### Approach: New `TrainModel` RPC

We will add a **dedicated gRPC RPC** that:
1. Client sends: model type, hyperparameters, dataset name/path on server
2. Server: loads the dataset from its local filesystem, trains the model, serializes it
3. Server returns: the serialized model bytes + metadata (accuracy, file format, etc.)
4. Client: saves the received bytes as a `.pkl` / `.joblib` file locally

### Alternatives Considered & Rejected

| Alternative | Why Rejected |
|---|---|
| Use existing ATen op interception for sklearn | ❌ sklearn doesn't use ATen ops — fundamentally incompatible |
| Server writes file to shared NFS/SMB folder | ❌ Requires shared filesystem setup — fragile, not portable |
| Use HTTP file transfer alongside gRPC | ❌ Adds a second protocol — unnecessary complexity |
| Stream the file via gRPC server streaming | Overkill for ~KB/MB files; simple unary RPC is sufficient. Can upgrade to streaming later if needed for very large models |

---

## Open Questions

> [!IMPORTANT]
> **Q1: Dataset** — What dataset should we use for the demo? Options:
> - **Synthetic data** generated on the server (e.g., `sklearn.datasets.make_regression`) — simplest, no file management needed
> - **A CSV file** placed on the server (e.g., Boston Housing, California Housing, Iris) — more realistic
> - **Both** — synthetic by default, with an option to specify a CSV path
>
> **Recommendation:** Use synthetic data by default for the demo (zero setup), but also support loading a CSV file on the server if a `dataset_path` is provided.

> [!IMPORTANT]
> **Q2: PyTorch Linear Regression too?** — Should we also include a PyTorch `nn.Linear` regression demo that **does** use the existing ATen op interception? This would showcase both:
> - sklearn path (new `TrainModel` RPC — whole-job delegation)
> - PyTorch path (existing op interception — per-op delegation)

> [!IMPORTANT]
> **Q3: Model serialization format** — Which format for the returned model file?
> - `.pkl` (pickle) — universal, works for both sklearn and PyTorch
> - `.joblib` — sklearn standard, slightly better for large numpy arrays
> - `.pt` (torch.save) — PyTorch standard for `state_dict`
>
> **Recommendation:** Use `.pkl` for sklearn models (it's the simplest and most universal), `.pt` for PyTorch models if we add that path.

---

## Proposed Changes

### Proto Definition

#### [MODIFY] [gpu_service.proto](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/gpu_service.proto)

Add a new `TrainModel` RPC and associated messages:

```protobuf
// New RPC for training ML models on server-side datasets
service GPUService {
  // ... existing RPCs ...
  rpc TrainModel (TrainRequest) returns (TrainResponse);
}

// Client → Server: training job specification
message TrainRequest {
  string model_type = 1;           // "linear_regression" or "random_forest"
  string dataset_name = 2;         // e.g., "california_housing", "synthetic"
  string dataset_path = 3;         // optional: absolute path to CSV on server
  map<string, string> hyperparams = 4;  // e.g., {"n_estimators": "100", "max_depth": "5"}
  float test_size = 5;             // train/test split ratio (default 0.2)
}

// Server → Client: trained model + metrics
message TrainResponse {
  bytes model_data = 1;            // serialized model file (pickle bytes)
  string model_format = 2;        // "pkl", "joblib", or "pt"
  string status = 3;               // "success" or "error"
  string error_message = 4;        // error details if status == "error"
  float train_score = 5;           // R² or accuracy on train set
  float test_score = 6;            // R² or accuracy on test set
  string model_type = 7;           // echo back which model was trained
  int32 num_samples = 8;           // number of training samples used
  int32 num_features = 9;          // number of features in dataset
}
```

After modifying the proto, regenerate the Python stubs:
```bash
cd GRPC_Network
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. gpu_service.proto
```

---

### Server-Side Training Logic

#### [NEW] [train_utils.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/train_utils.py)

New module containing the actual training logic. Keeps [server.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/server.py) clean.

**Responsibilities:**
- Load dataset (synthetic or from CSV)
- Train the requested model (LinearRegression / RandomForestRegressor)
- Serialize the trained model to bytes via `pickle.dumps()`
- Return model bytes + metrics (train/test R² scores)

```python
# Pseudo-structure:
def load_dataset(dataset_name, dataset_path=None):
    """Load from sklearn.datasets or CSV file."""
    ...

def train_model(model_type, X_train, y_train, hyperparams):
    """Instantiate and fit the model."""
    ...

def run_training_job(request) -> (model_bytes, metrics):
    """Orchestrate: load data → split → train → serialize → return."""
    ...
```

#### [MODIFY] [server.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/server.py)

Add the `TrainModel` RPC handler to `GPUServicer`:

```python
def TrainModel(self, request, context):
    """Handle training requests — loads data on server, trains, returns model bytes."""
    from train_utils import run_training_job
    model_bytes, metrics = run_training_job(request)
    return pb2.TrainResponse(
        model_data=model_bytes,
        model_format="pkl",
        status="success",
        train_score=metrics["train_score"],
        test_score=metrics["test_score"],
        ...
    )
```

---

### Client-Side Demo Scripts

#### [NEW] [demo_linear_regression.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/examples/demo_linear_regression.py)

Client script that:
1. Connects to the gRPC server
2. Sends a `TrainRequest` specifying `model_type="linear_regression"`
3. Receives the trained model bytes
4. Saves to `trained_linear_regression.pkl` locally
5. Optionally loads the `.pkl` and runs a prediction to verify it works

#### [NEW] [demo_random_forest.py](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/examples/demo_random_forest.py)

Same pattern as above but for `model_type="random_forest"` with configurable hyperparameters (`n_estimators`, `max_depth`, etc.).

---

### Sample Dataset on Server

#### [NEW] [datasets/](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/datasets/) (directory)

Optional directory for storing CSV datasets on the server. For the demo, we'll use `sklearn.datasets.make_regression()` / `fetch_california_housing()` so no file management is needed. But this directory provides a place for users to drop their own CSV files.

#### [NEW] [datasets/README.md](file:///c:/Users/abhil/Downloads/gpu/GPU-Sharing-Aplication/GRPC_Network/datasets/README.md)

Brief instructions on how to add custom datasets.

---

## Summary of New Files

| File | Purpose |
|---|---|
| `GRPC_Network/train_utils.py` | Server-side training logic (load data, fit model, serialize) |
| `GRPC_Network/datasets/README.md` | Instructions for custom datasets |
| `examples/demo_linear_regression.py` | Client demo — train LinearRegression on server, get `.pkl` back |
| `examples/demo_random_forest.py` | Client demo — train RandomForest on server, get `.pkl` back |

## Summary of Modified Files

| File | Changes |
|---|---|
| `GRPC_Network/gpu_service.proto` | Add `TrainModel` RPC, `TrainRequest`, `TrainResponse` messages |
| `GRPC_Network/gpu_service_pb2.py` | Auto-regenerated from proto |
| `GRPC_Network/gpu_service_pb2_grpc.py` | Auto-regenerated from proto |
| `GRPC_Network/server.py` | Add `TrainModel` handler to `GPUServicer` |
| `requirements.txt` | Add `scikit-learn>=1.3.0` |

---

## Verification Plan

### Automated Tests

```bash
# 1. Regenerate proto stubs
cd GRPC_Network
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. gpu_service.proto

# 2. Start the server
python GRPC_Network/server.py

# 3. In another terminal, run the demos
python examples/demo_linear_regression.py --host localhost --port 50055
python examples/demo_random_forest.py --host localhost --port 50055

# 4. Verify the .pkl files were created and are loadable
python -c "import pickle; m = pickle.load(open('trained_linear_regression.pkl','rb')); print(type(m), m.coef_.shape)"
```

### Manual Verification
- Confirm the `.pkl` file is created on the client side
- Load the `.pkl` file independently and run `model.predict()` to verify it's a working trained model
- Check server logs show the training job being processed
- Verify train/test scores are printed on the client side

---

## Execution Flow Diagram

```mermaid
sequenceDiagram
    participant Client as Client Machine
    participant Server as Server (GPU Host)
    
    Note over Server: Dataset lives here<br/>(CSV or synthetic)
    
    Client->>Server: TrainRequest<br/>model_type="linear_regression"<br/>dataset="synthetic"
    
    Note over Server: 1. Load dataset<br/>2. Train/test split<br/>3. model.fit(X_train, y_train)<br/>4. Evaluate scores<br/>5. pickle.dumps(model)
    
    Server->>Client: TrainResponse<br/>model_data=<pickle bytes><br/>train_score=0.95<br/>test_score=0.93
    
    Note over Client: Save model_data<br/>→ trained_model.pkl<br/><br/>Optionally verify:<br/>model.predict(X_test)
```
