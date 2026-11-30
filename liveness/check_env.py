"""Check that the environment is ready.

    python -m liveness.check_env          # no GPU work: versions + current GPU load (read-only)
    python -m liveness.check_env --gpu    # also runs a short test computation on the GPU

The default mode never starts work on the GPU. It only asks the NVIDIA driver how busy
the GPU is, so you can decide whether it is free before training on it.
"""
import argparse
import platform
import shutil
import subprocess
import sys
import time


def gpu_status() -> list[str]:
    """Read GPU name, memory use and utilisation from nvidia-smi (read-only query)."""
    if not shutil.which("nvidia-smi"):
        return ["nvidia-smi not found (no NVIDIA driver): training will run on the CPU"]
    query = "--query-gpu=name,memory.used,memory.total,utilization.gpu"
    out = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    lines = []
    for row in out.stdout.strip().splitlines():
        name, used, total, util = (x.strip() for x in row.split(","))
        lines.append(f"{name}: {used}/{total} MiB used, {util}% busy")
    return lines or ["nvidia-smi returned nothing"]


def gpu_test() -> None:
    """Run a few matrix multiplications on the GPU and time them."""
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA is NOT available to PyTorch: check the driver and that the CUDA build of torch is installed.")
    dev = torch.device("cuda")
    x = torch.randn(2048, 2048, device=dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        x = (x @ x).clamp_(-1, 1)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    print(f"CUDA test   OK on {torch.cuda.get_device_name(0)}: 10 matmuls (2048x2048) in {ms:.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="also run a short test on the GPU (uses the GPU!)")
    args = ap.parse_args()

    import cv2
    import matplotlib
    import mediapipe
    import numpy
    import pandas
    import sklearn
    import torch
    import torchvision

    print(f"Python      {sys.version.split()[0]} on {platform.system()} {platform.release()}")
    print(f"torch       {torch.__version__}  (built with CUDA {torch.version.cuda or 'none: CPU-only build'})")
    print(f"torchvision {torchvision.__version__}")
    print(f"mediapipe   {mediapipe.__version__}")
    print(f"opencv      {cv2.__version__}")
    print(f"numpy       {numpy.__version__} | scikit-learn {sklearn.__version__} | pandas {pandas.__version__} | matplotlib {matplotlib.__version__}")
    for line in gpu_status():
        print(f"GPU         {line}")

    if args.gpu:
        gpu_test()
    else:
        print("GPU test    skipped (run with --gpu to test CUDA; this uses the GPU)")


if __name__ == "__main__":
    main()
