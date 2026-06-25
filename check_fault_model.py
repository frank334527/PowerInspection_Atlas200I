import torch
from pathlib import Path

MODEL_PATHS = [
    Path(r"模型\故障\models\classifier\best_model.pth"),
    Path(r"模型\故障\models\anomaly\best_model.pth"),
]

def safe_load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)

def get_state_dict(obj):
    if isinstance(obj, dict):
        for key in ["state_dict", "model_state_dict", "model", "net"]:
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj

    if hasattr(obj, "state_dict"):
        return obj.state_dict()

    return None

def clean_key(k):
    if k.startswith("module."):
        return k[len("module."):]
    return k

def inspect_model(path):
    print("=" * 80)
    print(f"Model path: {path}")
    print(f"Exists: {path.exists()}")

    if not path.exists():
        return

    obj = safe_load(path)
    print(f"Checkpoint type: {type(obj)}")

    if isinstance(obj, dict):
        print("Checkpoint keys:")
        for k in obj.keys():
            print(f"  - {k}")

    sd = get_state_dict(obj)

    if sd is None:
        print("Could not extract state_dict.")
        return

    sd = {clean_key(k): v for k, v in sd.items() if torch.is_tensor(v)}

    print("\nPossible classifier output layers:")
    found = False

    for k, v in sd.items():
        if v.ndim == 2 and k.endswith("weight"):
            out_dim, in_dim = v.shape
            if out_dim <= 100:
                print(f"  {k}: shape={tuple(v.shape)}  --> output classes may be {out_dim}")
                found = True

    for k, v in sd.items():
        if v.ndim == 1 and k.endswith("bias"):
            if v.shape[0] <= 100:
                print(f"  {k}: shape={tuple(v.shape)}")

    if not found:
        print("No obvious final Linear layer found.")

if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    for p in MODEL_PATHS:
        inspect_model(p)