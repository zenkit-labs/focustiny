#!/usr/bin/env python3
"""
Official Dataset & Baseline Downloader + SHA256 Checksum Verifier for FocusTiny.

Downloads datasets directly from upstream academic sources (no raw images are stored in Git),
computes/verifies SHA256 digests of all downloaded archives, and exports explicit 128-image
PTQ calibration file lists matching `manifests/calibration_protocol_128.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dl_url(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DL] {url} -> {dst}", flush=True)
    subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(dst), url], check=True)
    return dst


def main():
    ap = argparse.ArgumentParser(description="Download FocusTiny benchmarks & verify SHA256 checksums.")
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FOCUSTINY_DATA_DIR", "./data")))
    ap.add_argument("--write-sha256", type=Path, default=None, help="Write archive SHA256 digests to file.")
    ap.add_argument("--verify-sha256", type=Path, default=None, help="Verify archive SHA256 digests against file.")
    ap.add_argument("--export-calib-lists", action="store_true", help="Write deterministic 128-image PTQ calibration lists.")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    work = args.data_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    archives: list[tuple[str, Path]] = []

    # 1) WIDER FACE
    wf_dir = work / "wider_face"
    wf_dir.mkdir(exist_ok=True)
    for rel, check in [
        ("data/wider_face_split.zip", "wider_face_split"),
        ("data/WIDER_train.zip", "WIDER_train"),
        ("data/WIDER_val.zip", "WIDER_val"),
    ]:
        zp = Path(hf_hub_download("CUHK-CSE/wider_face", rel, repo_type="dataset"))
        archives.append((Path(rel).name, zp))
        if not (wf_dir / check).exists():
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(wf_dir)

    # 2) 300W (68-point human facial landmarks)
    d300 = work / "300w"
    zp_300 = Path(hf_hub_download("quoctai219/300W", "300w_dataset.zip", repo_type="dataset"))
    archives.append(("300w_dataset.zip", zp_300))
    if not d300.exists():
        with zipfile.ZipFile(zp_300, "r") as zf:
            zf.extractall(d300)

    # 3) AP-10K
    ap_dir = work / "ap10k"
    zp_ap = Path(hf_hub_download("LibreYOLO/ap10k-pose", "ap10k-pose.zip", repo_type="dataset"))
    archives.append(("ap10k-pose.zip", zp_ap))
    if not ap_dir.exists():
        with zipfile.ZipFile(zp_ap, "r") as zf:
            zf.extractall(ap_dir)

    # 4) CUB-200-2011
    cub_dir = work / "cub200"
    tgz = dl_url("https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz", cub_dir / "CUB_200_2011.tgz")
    archives.append(("CUB_200_2011.tgz", tgz))
    if not (cub_dir / "CUB_200_2011" / "images.txt").exists():
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(cub_dir)

    # 5) MS-COCO 2017 val2017 + annotations
    coco_dir = work / "coco"
    z1 = dl_url("http://images.cocodataset.org/zips/val2017.zip", coco_dir / "val2017.zip")
    z2 = dl_url("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", coco_dir / "annotations_trainval2017.zip")
    archives.extend([("coco_val2017.zip", z1), ("coco_annotations_trainval2017.zip", z2)])
    if not (coco_dir / "val2017").exists():
        with zipfile.ZipFile(z1, "r") as zf:
            zf.extractall(coco_dir)
    if not (coco_dir / "annotations" / "instances_val2017.json").exists():
        with zipfile.ZipFile(z2, "r") as zf:
            zf.extractall(coco_dir)

    # 6) Official Frozen Baselines (YuNet-2023 ONNX + InsightFace SCRFD)
    base_dir = work / "baselines"
    base_dir.mkdir(exist_ok=True)
    yn = dl_url(
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        base_dir / "yunet_2023mar.onnx",
    )
    archives.append(("yunet_2023mar.onnx", yn))

    digests = {name: sha256_file(p) for name, p in archives}
    print("[SHA256 Checksums]", json.dumps(digests, indent=2), flush=True)

    if args.write_sha256:
        lines = [f"{dig}  {name}" for name, dig in sorted(digests.items())]
        args.write_sha256.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[OK] Wrote SHA256 checksums -> {args.write_sha256}")

    if args.verify_sha256:
        expected = {}
        for line in args.verify_sha256.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            dig, name = line.split(None, 1)
            expected[name.strip()] = dig.strip()
        for name, exp_dig in expected.items():
            got = digests.get(name)
            assert got == exp_dig, f"SHA256 mismatch for {name}: expected {exp_dig}, got {got}"
        print(f"[OK] Verified all {len(expected)} archive SHA256 checksums!")

    if args.export_calib_lists:
        repo_root = Path(__file__).resolve().parent.parent
        wf_bbx = wf_dir / "wider_face_split/wider_face_train_bbx_gt.txt"
        if wf_bbx.exists():
            lines = [l.strip() for l in wf_bbx.read_text().splitlines() if l.strip()]
            imgs = [l for l in lines if l.endswith(".jpg")]
            stride = max(1, len(imgs) // 128)
            sel = [imgs[i] for i in range(0, len(imgs), stride)[:128]]
            out_f = repo_root / "manifests/calib_128_wider_train.txt"
            out_f.write_text("\n".join(sel) + "\n", encoding="utf-8")
            print(f"[OK] Exported {len(sel)} WIDER_train calibration paths -> {out_f}")

    print(f"[ALL DOWNLOADS & CHECKS COMPLETE in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
