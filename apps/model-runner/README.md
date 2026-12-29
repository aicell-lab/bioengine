# BioImage.IO ModelRunner – Deployment Overview

## Overview

**ModelRunner** is a BioEngine application built on **Ray Serve** that provides standardized loading, validation, and execution of BioImage.IO models.
It is implemented as a **two-deployment architecture**:

1. **Entry Deployment (CPU)** – ingress, metadata handling, validation, caching, and request routing
2. **Runtime Deployment (GPU)** – unified execution environment for model testing and inference

This separation enables clear responsibility boundaries, efficient resource utilization, and isolation of heavy ML dependencies to GPU-backed workers.

## Core BioEngine Base Packages

These packages are shared by all BioEngine applications. They are intentionally kept **minimal** to maximize compatibility across environments and deployments.

```
httpx==0.28.1
hypha-rpc==0.21.40
pydantic==2.11.9
```

### Package Roles

* **httpx**
  Used for web communication, including model downloads and external service calls.

* **hypha-rpc**
  Provides communication with **Hypha** services and infrastructure components.

* **pydantic**
  Used for schema definitions of services.

## ModelRunner Architecture

ModelRunner consists of two Ray Serve deployments:

```
[ Client / User ]
        |
        v
+-----------------------+
| Entry Deployment (CPU)|
+-----------------------+
        |
        v
+------------------------+
| Runtime Deployment (GPU)|
+------------------------+
```

## ModelRunner – Entry Deployment (CPU)

**Responsibilities**

The entry deployment acts as the ingress and control plane for ModelRunner. It:

* Receives and validates user requests
* Downloads models and manages the local model cache
* Extracts and serves model metadata (RDF)
* Validates model metadata via `bioimageio.core`
* Forwards model testing and inference requests to the runtime deployment

This deployment is designed to run **without GPU** and remain lightweight.

**Dependencies**

```text
bioimageio.core==0.9.5
numpy==1.26.4
tqdm>=4.64.0
aiofiles>=23.0.0
```

## ModelRunner – Runtime Deployment (GPU)

**Responsibilities**

The runtime deployment is responsible for **model execution**. It:

* Runs model testing
* Executes inference
* Selects the appropriate backend (PyTorch, TensorFlow, ONNX, etc.) based on the model format

This deployment is GPU-backed and contains all heavy ML dependencies.

**Design Note – Universal Runtime**

All supported frameworks are installed together to form a **single universal runtime image**.
This avoids the need for model-type-specific runtimes and simplifies scheduling, deployment, and maintenance at the cost of a larger runtime environment.

**Dependencies**

```text
bioimageio.core==0.11.0
careamics==0.0.16
cellpose==4.2.1.1
dinov3 (git)
numpy==1.26.4
onnxruntime==1.20.1
scikit-image==0.25.2
stardist==0.9.1
tensorflow==2.16.1
timm==1.0.27
torch==2.7.1
torchvision==0.22.1
xarray==2025.1.2
```

Notes:

* This environment supports:

  * PyTorch models
  * TensorFlow models
  * ONNX models
  * Cellpose-4 workflows (Cellpose-SAM, Cellpose-DINO)
  * CAREamics-based workflows

  Cellpose-3 models (`CELLPOSE3_MODELS`) are supported too, and run **here**: the
  default runtime ships Cellpose 4, whose API those architectures do not survive,
  so `infer` runs them in a second venv built from `requirements-cellpose3.txt`.
  The choice is automatic and per model id — callers pass the same arguments
  either way and need no separate service.
* All versions are **strictly pinned** to ensure reproducibility and avoid runtime incompatibilities.

## Using the Service

**Service ID**: `bioimage-io/model-runner` · **Server**: `https://hypha.aicell.io`

```python
import asyncio
from hypha_rpc import connect_to_server

server = await connect_to_server({"server_url": "https://hypha.aicell.io", "token": token})
svc = await server.get_service("bioimage-io/model-runner")

# Search for models
models = await svc.search_models(keywords=["nuclei", "segmentation"], limit=10)

# Get model metadata
rdf = await svc.get_model_rdf(model_id="affable-shark")

# Run BioImage.IO compliance tests (async: test() returns a run id, then poll)
test_run_id = await svc.test(model_id="affable-shark")
while True:
    status = await svc.get_test_status(test_run_id=test_run_id)
    if status["completed_at"] is not None:   # terminal; queue_position == 0
        break
    await asyncio.sleep(2)
report = status["result"]                    # the test report, or {"error": ...} on failure
print(report["status"])                      # "passed", "valid-format", or "failed"

# Get model documentation (README) to verify domain compatibility
doc = await svc.get_model_documentation(model_id="affable-shark")
```

Inference is also asynchronous — `infer()` returns a `request_id`; poll `get_infer_status`
until the result is ready. `inputs` accepts an HTTPS URL or a file path from `get_upload_url`:

```python
import asyncio

request_id = await svc.infer(model_id="affable-shark", inputs="<url-or-upload-file-path>")
while True:
    status = await svc.get_infer_status(request_id=request_id)
    if status["completed_at"] is not None:
        break
    await asyncio.sleep(1)
result = status["result"]                    # dict keyed by output id, or {"error": ...}
```

When the image is sent as an array, a result of up to 4 MB comes back as arrays; when it is
sent as an address or a file path, one of up to about 260 kB. A larger one comes back as
download links (`.npy` files, valid for one hour). Pass `return_download_url=True` to get
links always: over plain HTTP, and with a client older than hypha-rpc 0.20.47, which may
wait for ever for an answer above 260 kB. A Model Runner deployed without a token
(`is_anonymous` in `get_status`) cannot give links: there a larger result makes the
request `failed`, `return_download_url=True` is refused, and over plain HTTP no array can
be fetched at all.

A GPU holds one model, and to load another one takes 10 to 30 s and more. Waiting images for
the loaded model go first, and nobody waits longer than 60 s behind them. So send all images of
one model before the next model. `(await svc.get_status())["gpus"]` names the model that each GPU
has loaded.

### A model with its own environment

Most models run without this, also those that name an environment of their own. When a package
is missing here, `infer` says so, for example `No module named 'sam3'`. Then
`custom_environment=True` runs the model in the conda environment that its weights name. The
first use builds that environment, which can take many minutes; `state` is `env_setup`
meanwhile. When another one is built, those that nobody has used for a week are removed, and more
when the disk space for these environments is used up.

### Adjusting pre/postprocessing

`infer` takes `preprocessing` and `postprocessing` as `{op_id: {kwarg: value}}`, patching
the ops the model's RDF declares. The patch applies to an in-memory copy — the published
artifact is never modified — and a changed override set reloads the resident pipeline. An
op id the model does not declare is an error.

```python
request_id = await svc.infer(
    model_id="idealistic-eagle",
    inputs=image,
    preprocessing={"scale_range": {"min_percentile": 5, "max_percentile": 95}},
    postprocessing={"cellpose_flow_dynamics": {"flow_threshold": 0.6, "min_size": 100}},
)
```

Passing `None` instead of a kwarg dict **drops** the op, which is how you get a model's
raw output. `bioimageio.core` can only skip a processing stage as a whole — the declared
tensor shapes assume the ops ran — so dropping one op drops all of them on that side, and
mixing a drop with a kwarg patch in the same direction is an error. For a Cellpose model,
dropping the flow dynamics returns the flow field instead of instance labels:

```python
request_id = await svc.infer(
    model_id="idealistic-eagle",
    inputs=image,
    postprocessing={"cellpose_flow_dynamics": None},   # (1, 3, y, x) flow field
)
```

### Key pitfalls

- **Output key varies by model**: Read `outputs[0].id` from the RDF — do not assume `"output0"`.
- **Domain mismatch**: Always call `get_model_documentation()` before running inference — many models are domain-specific (e.g. trained on histology, not fluorescence microscopy).
- **Search keywords are AND-matched**: If `"denoising"` returns few results, try synonyms: `"restoration"`, `"noise"`.
