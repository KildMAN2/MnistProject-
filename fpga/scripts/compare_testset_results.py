"""Compare the SV model's full-test-set results with the labels and with the Python models.

Reads fpga/tb/ts_sv_results.txt (or several part files written with +OUT=...), produced by
fpga/tb/tb_snn_testset.sv, and fpga/tb/vectors/ts_golden.txt (export_testset_vectors.py).

Run from the repository root:
    py -m fpga.scripts.compare_testset_results
    py -m fpga.scripts.compare_testset_results fpga/tb/ts_sv_part0.txt fpga/tb/ts_sv_part1.txt

Prints and writes fpga/tb/ts_comparison.txt:
  * accuracy of the SV model, of Int16SNN and of the float model on the same images
  * prediction agreement SV vs Int16SNN and SV vs float
  * spike-count agreement SV vs Int16SNN (all 10 counts of every image)
  * the confusion matrix of the SV model and the list of any disagreeing images
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from software.paths import REPO_ROOT

TB_DIR = REPO_ROOT / "fpga" / "tb"


def read_rows(path: Path) -> dict[int, list[int]]:
    rows = {}
    for line in path.read_text().split("\n"):
        if line.strip():
            values = [int(v) for v in line.split()]
            rows[values[0]] = values
    return rows


def main() -> None:
    sv_files = [Path(p) for p in sys.argv[1:]] or [TB_DIR / "ts_sv_results.txt"]
    sv: dict[int, list[int]] = {}
    for f in sv_files:
        sv.update(read_rows(f))
    golden = read_rows(TB_DIR / "vectors" / "ts_golden.txt")

    idx = sorted(sv)
    missing = [i for i in idx if i not in golden]
    if missing:
        raise SystemExit(f"images without golden data: {missing[:10]}")

    label = np.array([golden[i][1] for i in idx])
    int_pred = np.array([golden[i][2] for i in idx])
    int_cnt = np.array([golden[i][3:13] for i in idx])
    float_pred = np.array([golden[i][13] for i in idx])
    sv_label = np.array([sv[i][1] for i in idx])
    sv_pred = np.array([sv[i][2] for i in idx])
    sv_cnt = np.array([sv[i][3:13] for i in idx])
    if not np.array_equal(sv_label, label):
        raise SystemExit("label mismatch between SV results and golden file")

    n = len(idx)
    out = []
    out.append(f"images compared: {n}  (indices {idx[0]}..{idx[-1]})")
    out.append(f"SV model accuracy:        {np.sum(sv_pred == label):5d} / {n} = {100 * np.mean(sv_pred == label):.2f}%")
    out.append(f"Int16SNN accuracy:        {np.sum(int_pred == label):5d} / {n} = {100 * np.mean(int_pred == label):.2f}%")
    if float_pred[0] >= 0:
        out.append(f"float model accuracy:     {np.sum(float_pred == label):5d} / {n} = {100 * np.mean(float_pred == label):.2f}%")
    out.append(f"SV vs Int16SNN prediction agreement: {np.sum(sv_pred == int_pred)} / {n}")
    if float_pred[0] >= 0:
        out.append(f"SV vs float prediction agreement:    {np.sum(sv_pred == float_pred)} / {n}")
    same_counts = np.all(sv_cnt == int_cnt, axis=1)
    out.append(f"SV vs Int16SNN identical spike counts (all 10 per image): {np.sum(same_counts)} / {n}")
    ties = np.sum(np.sum(sv_cnt == sv_cnt.max(axis=1, keepdims=True), axis=1) > 1)
    out.append(f"images whose maximum count is tied (resolved to the lowest index): {ties}")

    out.append("")
    out.append("SV confusion matrix (rows = true digit, columns = SV prediction)")
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(label, sv_pred):
        cm[t, p] += 1
    out.append("      " + " ".join(f"{c:5d}" for c in range(10)))
    for t in range(10):
        out.append(f"  {t}:  " + " ".join(f"{cm[t, c]:5d}" for c in range(10)))

    diff = [i for i, ok in zip(idx, same_counts) if not ok]
    out.append("")
    out.append(f"images where SV differs from Int16SNN: {len(diff)}" + (f" -> {diff[:50]}" if diff else ""))

    text = "\n".join(out)
    print(text)
    (TB_DIR / "ts_comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
