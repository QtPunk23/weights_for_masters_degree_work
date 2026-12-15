# Model checkpoints

Store approved model weights here. Supported binary extensions are tracked by Git LFS through
`.gitattributes` (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.keras`, `.h5`).

For each checkpoint, also save a small JSON/YAML metadata file containing at least:

- model architecture and version;
- feature names and order;
- label mapping;
- preprocessing/scaler parameters or a versioned reference to them;
- training configuration and random seed;
- dataset version/hash and split identifier;
- metrics and code commit hash;
- Python and library versions.

Never load untrusted pickle/joblib files. Treat model artifacts as executable-sensitive inputs.
