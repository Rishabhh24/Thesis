"""
00_setup.py
───────────
Installs all required dependencies for the construction safety pipeline.
Run this FIRST before anything else.

Usage:
    python scripts/00_setup.py
"""

import subprocess
import sys
import os


def run(cmd: str):
    print(f"\n▶  {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Command failed: {cmd}")
        sys.exit(1)


def check_cuda():
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"✅ CUDA available — GPU: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("⚠️  CUDA not available — training will run on CPU (very slow).")
            print("   Make sure you have CUDA 11.8+ and the correct torch version installed.")
        return cuda_available
    except ImportError:
        return False


def main():
    print("=" * 60)
    print("  Construction Safety AI — Environment Setup")
    print("=" * 60)

    # ── Core ML packages ───────────────────────────────────────
    print("\n[1/4] Installing core packages...")
    run("pip install ultralytics==8.3.0")          # YOLOv11 included
    run("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    run("pip install opencv-python-headless")
    run("pip install matplotlib seaborn pillow")
    run("pip install numpy pandas scikit-learn")
    run("pip install tqdm pyyaml")

    # ── SAM-2 ─────────────────────────────────────────────────
    print("\n[2/4] Installing SAM-2...")
    run("pip install 'git+https://github.com/facebookresearch/sam2.git'")

    # ── Dataset & experiment tracking ─────────────────────────
    print("\n[3/4] Installing Roboflow + experiment tracking...")
    run("pip install roboflow")
    run("pip install wandb")                        # optional but recommended

    # ── Albumentations for augmentation ───────────────────────
    print("\n[4/4] Installing augmentation library...")
    run("pip install albumentations")

    # ── Verify CUDA ───────────────────────────────────────────
    print("\n[Check] Verifying CUDA...")
    check_cuda()

    print("\n" + "=" * 60)
    print("✅  Setup complete! Next step:")
    print("    python scripts/01_prepare_dataset.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
