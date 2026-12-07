"""Export the MNIST test set for the full-test-set run of the SV model (tb_snn_testset.sv).

For every test image this writes the raw pixels (what the hardware receives), the true label,
and what the Python models predict, so the SV result can be compared image by image:
  * Int16SNN (integer reference = the model the SV RTL must match bit for bit)
  * MNISTSNN (floating-point trained model), if snntorch and the checkpoint are available

Run from the repository root:
    py -m fpga.scripts.export_testset_vectors            (all 10,000 test images)
    py -m fpga.scripts.export_testset_vectors --count 500

MNIST is read with torchvision (data/MNIST, download=False) when it is installed; otherwise the
raw files data/MNIST/raw/t10k-*-ubyte(.gz) are parsed directly.

Output (fpga/tb/vectors/):
  ts_pixels.mem   count*784 lines, 2 hex digits, image-major      -> $readmemh in the testbench
  ts_labels.mem   count lines, 1 hex digit (true label)            -> $readmemh in the testbench
  ts_golden.txt   count lines "index label int_pred c0..c9 float_pred" (decimal, -1 = not run)
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import torch

from software.paths import DATA_DIR, DEFAULT_CHECKPOINT, INT16_DIR, REPO_ROOT
from software.quantization.quantization import Int16SNN, quantized_spike_counts

VEC_DIR = REPO_ROOT / "fpga" / "tb" / "vectors"
BATCH = 500


def _read_idx(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist_test() -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [N,28,28], labels uint8 [N]) of the MNIST test split."""
    try:
        from torchvision import datasets

        ds = datasets.MNIST(str(DATA_DIR), train=False, download=False)
        return ds.data.numpy().astype(np.uint8), ds.targets.numpy().astype(np.uint8)
    except Exception:  # torchvision missing or a different data layout: parse raw files
        raw = DATA_DIR / "MNIST" / "raw"

        def find(stem: str) -> Path:
            for name in (stem, stem + ".gz"):
                if (raw / name).exists():
                    return raw / name
            raise FileNotFoundError(f"{stem} not found in {raw}")

        images = _read_idx(find("t10k-images-idx3-ubyte"))
        labels = _read_idx(find("t10k-labels-idx1-ubyte"))
        return images, labels


def float_predictions(images_u8: np.ndarray) -> np.ndarray | None:
    """Predictions of the trained floating-point model, or None if it cannot be loaded."""
    try:
        from software.snn.model import MNISTSNN, predict_from_spikes
    except Exception as exc:
        print(f"float model skipped ({exc})")
        return None
    ckpt = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ckpt  # hidden_size, beta, threshold, num_steps are stored at the top level
    model = MNISTSNN(
        hidden_size=cfg.get("hidden_size", 256),
        beta=cfg.get("beta", 0.95),
        threshold=cfg.get("threshold", 1.0),
        num_steps=cfg.get("num_steps", 25),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(images_u8), BATCH):
            x = torch.tensor(images_u8[i:i + BATCH], dtype=torch.float32).div(255.0).unsqueeze(1)
            preds.append(predict_from_spikes(model(x)).numpy())
    return np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=10000, help="number of test images (from index 0)")
    args = parser.parse_args()

    images, labels = load_mnist_test()
    count = min(args.count, len(images))
    images, labels = images[:count], labels[:count]

    model = Int16SNN(INT16_DIR)
    int_counts = []
    for i in range(0, count, BATCH):
        x = torch.tensor(images[i:i + BATCH], dtype=torch.float32).div(255.0).unsqueeze(1)
        int_counts.append(quantized_spike_counts(model(x)).numpy())
    int_counts = np.concatenate(int_counts)
    int_pred = int_counts.argmax(axis=1)  # first maximum = lowest index on ties, like argmax10.sv

    fpred = float_predictions(images)
    if fpred is None:
        fpred = np.full(count, -1)

    VEC_DIR.mkdir(parents=True, exist_ok=True)
    with (VEC_DIR / "ts_pixels.mem").open("w") as f:
        f.write("\n".join(f"{p:02x}" for p in images.reshape(-1)) + "\n")
    with (VEC_DIR / "ts_labels.mem").open("w") as f:
        f.write("\n".join(f"{int(v):x}" for v in labels) + "\n")
    with (VEC_DIR / "ts_golden.txt").open("w") as f:
        for i in range(count):
            cnt = " ".join(str(int(c)) for c in int_counts[i])
            f.write(f"{i} {int(labels[i])} {int(int_pred[i])} {cnt} {int(fpred[i])}\n")

    acc_int = 100.0 * np.mean(int_pred == labels)
    print(f"exported {count} images to {VEC_DIR}")
    print(f"Int16SNN accuracy: {acc_int:.2f}%")
    if fpred[0] >= 0:
        print(f"float model accuracy: {100.0 * np.mean(fpred == labels):.2f}%")
        print(f"int vs float agreement: {100.0 * np.mean(fpred == int_pred):.2f}%")


if __name__ == "__main__":
    main()
