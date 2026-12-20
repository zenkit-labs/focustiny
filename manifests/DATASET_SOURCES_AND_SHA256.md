# Official Dataset Sources, Licenses, and SHA256 Verification

To respect upstream dataset licenses, **no raw dataset images are redistributed in this repository**. All experiments can be reproduced from official upstream archives using `scripts/download_datasets.py` and the exact split manifests in `manifests/`.

## 1. Upstream Sources & Archive Filenames

| Benchmark / Baseline | Upstream URL / Identifier | Archive Filename(s) | Split Role in FocusTiny |
|---|---|---|---|
| **WIDER FACE** | `CUHK-CSE/wider_face` (official CUHK mirror) | `WIDER_train.zip`, `WIDER_val.zip`, `wider_face_split.zip` | `WIDER_train` (12,845 imgs) for training & 128-img PTQ calibration; `WIDER_val` (3,226 imgs; `wider_val_3226.txt` & `wider_val_realblur2_22faces.json`) for detection evaluation |
| **300W (68-pt Human GT)** | `https://ibug.doc.ic.ac.uk/resources/300-W/` (`quoctai219/300W` mirror) | `300w_dataset.zip` | 100% independent human-annotated face eye evaluation (`300w_600.txt`, 600 indoor+outdoor images; zero training overlap) |
| **CUB-200-2011** | `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz` | `CUB_200_2011.tgz` | Official train (5,994) for FocusAnimal training; official test (`cub200_test_eye_manifest.txt`, 5,623 visible-eye birds) for human-GT bird eye evaluation |
| **AP-10K** | `https://github.com/AlexTheBad/AP-10K` (`LibreYOLO/ap10k-pose`) | `ap10k-pose.zip` | Official train (7,023) for FocusAnimal training; official val (`ap10k_val_eye_manifest.txt`, 977 visible-eye mammals across 54 species) for human-GT mammal eye evaluation |
| **MS-COCO 2017** | `http://images.cocodataset.org/zips/val2017.zip` & `annotations_trainval2017.zip` | `val2017.zip`, `annotations_trainval2017.zip` | Sorted index positions `0..3399` (2,566 target imgs) for wildlife training; disjoint positions `3400..4999` (`animal_4cls_eval_2005.json`, 1,205 imgs) for eval; `coco_face_neg_500.txt` & `coco_animal_neg_500.txt` for unseen 500-img FPPI |
| **YuNet-2023 Baseline** | `https://github.com/opencv/opencv_zoo` | `face_detection_yunet_2023mar.onnx` | Frozen FP32 pretrained baseline |
| **SCRFD-500M / 10GF** | `https://github.com/deepinsight/insightface` (`buffalo_s`, `buffalo_l`) | `det_500m.onnx`, `det_10g.onnx` | `det_500m.onnx` frozen FP32 & `WIDER_train`-calibrated INT8 QDQ baseline; `det_10g.onnx` strictly offline `WIDER_train` pseudo-label teacher |

## 2. Automated Download, Calibration-List Export & SHA256 Checksum Recording

```bash
python3 scripts/download_datasets.py --data-dir ./data --write-sha256 manifests/SHA256SUMS.local.txt --export-calib-lists
```

Running `download_datasets.py` downloads all archives from their official sources, computes and verifies SHA256 checksums, verifies 100% match against all eight manifest files in `manifests/`, and writes the explicit 128-image PTQ calibration file lists (`calib_128_wider_train.txt` and `calib_128_wildlife_train.txt`).
