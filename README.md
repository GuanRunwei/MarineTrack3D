<div align="center">

# 🚢 MarineTrack3D & Hydro-Track3D

### MarineTrack3D: Benchmarking Trustworthy 3D Joint Detection and Tracking with Hydrodynamic Priors on Dynamic Water Surfaces

[![Paper](https://img.shields.io/badge/Manuscript-IEEE%20TPAMI%20Submission-b31b1b.svg)](#citation)
[![Dataset](https://img.shields.io/badge/Annotations-Google%20Drive%20(CC%20BY--NC%204.0)-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1DCJcoMeBOoOp6_PQm2buhlM_TeX4pGsK)
[![Raw Data](https://img.shields.io/badge/Raw%20Sensors-Pohang%20Canal%20Dataset-0077b6.svg)](https://sites.google.com/view/pohang-canal-dataset/home)
[![Framework](https://img.shields.io/badge/MMDetection3D-v1.4.0-blue.svg)](https://github.com/open-mmlab/mmdetection3d)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-green.svg)](LICENSE)

**Runwei Guan**, **Shaofeng Liang**, **Guanhua Ding**, **Xiaolou Sun**, **Dongming Wu**, **Daizong Liu**, **Xiaohui Zhu**, **Wanjie Sun**, **Henghui Ding**, **Xiangyu Yue**, **Ryan Wen Liu**, and **Hui Xiong** (Fellow, IEEE)

<p align="center">
  <img src="assets/teaser.jpg" width="96%" alt="MarineTrack3D Multi-Frame 3D Tracking Showcase"/>
</p>

</div>

---

## 📋 Table of Contents

- [Highlights](#-highlights)
- [MarineTrack3D Benchmark](#-marinetrack3d-benchmark)
- [Hydro-Track3D Framework](#-hydro-track3d-framework)
- [Main Benchmark Results](#-main-benchmark-results)
- [Qualitative & Mechanism Visualizations](#-qualitative--mechanism-visualizations)
- [Installation](#%EF%B8%8F-installation)
- [Dataset Preparation](#-dataset-preparation)
  - [Step 1: Download Raw Sensor Data (Pohang Canal Dataset)](#step-1-download-raw-sensor-data-pohang-canal-dataset)
  - [Step 2: Download MarineTrack3D Tracking Annotations (Google Drive)](#step-2-download-marinetrack3d-tracking-annotations-google-drive)
  - [Step 3: Expected Directory Layout](#step-3-expected-directory-layout)
  - [Step 4: Compact LiDAR Point Clouds & Optional Info Rebuild](#step-4-compact-lidar-point-clouds--optional-info-rebuild)
  - [Coordinate & Box Conventions](#coordinate--box-conventions)
- [Training & Evaluation](#-training--evaluation)
  - [Stage 1: Single-Frame 3D Detection & ROW-Fusion](#stage-1-single-frame-3d-detection--row-fusion)
  - [Stage 2: End-to-End Hydro-Track3D Training & Evaluation](#stage-2-end-to-end-hydro-track3d-training--evaluation)
  - [Optical Sensor Corruption Stress Tests](#optical-sensor-corruption-stress-tests)
  - [Tracking-by-Detection (TBD) 9-Tracker Benchmark](#tracking-by-detection-tbd-9-tracker-benchmark)
  - [Cross-Dataset Generalization on LCOD](#cross-dataset-generalization-on-lcod)
- [Repository Structure](#-repository-structure)
- [Citation](#-citation)
- [License & Acknowledgements](#-license--acknowledgements)

---

## ✨ Highlights

- **MarineTrack3D Benchmark**: The largest real-world multimodal (360° Ouster OS1-128 LiDAR + forward stereo cameras + 100 Hz IMU) 3D maritime joint detection and tracking benchmark, featuring **80,277 synchronized frames** (10 Hz, 134 min, 19.7 km), **313,996 full-extent 9-DoF 3D bounding boxes** (yaw, pitch, roll), and **1,428 split-level persistent 3D trajectories** (806 unique global vessels / 2,396 20 s clip tracklets) across **day and night (33.4%)** voyages up to **178.9 m**.
- **Overcoming the Maritime Multimodal Inversion Trap**: Standard dense BEV camera lifting (BEVFusion-LC, JDT3D-LC) suffers severe degradation on dynamic water surfaces due to specular waterline reflections and 22.6% stereo FoV asymmetry. Our **Ray-Orthogonal Waterline Fusion (ROW-Fusion)** strictly truncates sub-waterline reflections, applies Dirichlet evidential gating with exact out-of-FoV fallback, and decouples LiDAR radial depth from multimodal tangential refinement.
- **Physics-Informed End-to-End 3D Tracking (Hydro-Track3D)**: Unifies **ROW-Fusion**, a **Surge-Sway Hydrodynamic Reasoner** (SE(3) ego-aligned memory, zero-initialized residual calibration, contrastive Re-ID, non-holonomic surge-sway forecasting), and an **Inertial-Sea Reference Prior (ISR-Prior)** (Gyro-RANSAC ego-motion alignment, hull-scale adaptive gating, online 180° bow-stern polarity rectification, zero-coast output gating).
- **SOTA Performance & Trustworthy Fallback**: With only **22.16M parameters** (2.6× lighter than JDT3D-LC), **Hydro-Track3D-LC** achieves **50.35% mAP₃D**, **59.00% mAP_BEV**, **35.89% AMOTA**, **40.31% AMOTA_C3**, **0.898 m AMOTP**, and **345 IDS** (35.8%–44.4% fewer switches than leading TBD pipelines), while sustaining **35.99% AMOTA under 100% camera blackout** and **29.99% AMOTA beyond 100 m** (4.6× JDT3D-LC).
- **Strong Cross-Dataset Generalization**: Plug-and-play **ROW-Fusion** transfers directly to the freshwater **LCOD** benchmark (ICRA 2024), reaching **22.01% test 3D mAP₅₀** (+7.58 over CenterPoint, 1.97× BEVFusion-LC) with **48.1% unseen-date retention**.

---

## 🌊 MarineTrack3D Benchmark

MarineTrack3D is built upon raw multimodal recordings from four coastal and canal voyages (`00`–`03`) of the [Pohang Canal Dataset](https://sites.google.com/view/pohang-canal-dataset/home), enriched with full-extent 360° 9-DoF 3D bounding boxes, globally consistent vessel identities, clip-level leak-free splits, and Gyro-RANSAC 6-DoF ego-poses.

| Property | MarineTrack3D Statistics |
| :--- | :--- |
| **Sensors** | 360° 128-beam LiDAR (10 Hz) + Forward Stereo RGB (`1080×2048`, 58.9° FoV) + 100 Hz IMU |
| **Total Frames / Duration** | **80,277 frames** across **401 non-overlapping 20 s clips** (134 min, 19.7 km) |
| **3D Bounding Boxes** | **313,996 full-extent 9-DoF boxes** (`x, y, z, l, w, h, yaw, pitch, roll`) |
| **Persistent Trajectories** | **806 global physical trajectories** / **1,428 split-level segments** / **2,396 clip tracklets** |
| **Categories (5 classes)** | `boat` (282,860), `sailboat` (19,574), `buoy` (4,988), `ship` (3,362), `yacht` (3,212) |
| **Detection Range / Night Share** | Up to **178.9 m** (360°); **33.4% nighttime** (sequence `01`); **22.6%** stereo FoV overlap |
| **Hull Scale Span** | **95×** length ratio (**0.96 m** buoys to **91.0 m** commercial ships) |

### Official Clip-Level Splits

All splits partition continuous 20 s clips without cross-split frame leakage and retain open-water empty frames to penalize false alarms:

| Split | 20 s Clips | Keyframes | 9-DoF 3D Boxes | Tracking Protocol |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 282 | 56,453 | 206,232 | `tracking/v1.0-trainval` (342 clips, 68,462 frames, 271,131 boxes) |
| **Val** | 60 | 12,009 | 64,899 | `tracking/v1.0-trainval` (merged with Train) |
| **Test** | 59 | 11,815 | 42,865 | `tracking/v1.0-test` (59 clips, 11,815 frames, 42,865 boxes) |
| **Total** | **401** | **80,277** | **313,996** | Full benchmark (sequences `00`–`03`) |

---

## 🏗️ Hydro-Track3D Framework

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="Hydro-Track3D End-to-End Architecture"/>
</p>

Hydro-Track3D consists of a GroupNorm-stabilized LiDAR backbone (eliminating BatchNorm statistics drift over sparse open water) coupled with three domain-grounded modules:

1. **Module 1 — Ray-Orthogonal Waterline Fusion (ROW-Fusion)** (`projects/Maritime3D/maritime3d/row_fusion_centerpoint.py`):
   - **5-Point Hull BEV Encoding**: Samples BEV features and point density at the box center and four oriented hull corners to capture elongated ships up to 91 m.
   - **Waterline-Truncated RoI Attention**: Strictly caps the lower 2D projection boundary at the hull waterline (`+2 px`) to reject inverted specular water reflections.
   - **Dirichlet Evidential Gating**: Combines epistemic uncertainty, visibility fraction, illumination statistics, local point density, and range with a hard out-of-FoV indicator for zero-degradation LiDAR fallback.
   - **Ray-Orthogonal Decoupled Refinement**: Regresses radial depth (`Δρ, Δz`) purely from LiDAR while refining tangential offset, dimensions, heading, and IoU-calibrated quality from gated multimodal queries.

2. **Module 2 — Surge-Sway Hydrodynamic Reasoner** (`projects/JDT3D/tracking_plugin/models/trackers/hydro_track3d_v3.py`):
   - **SE(3) Ego-Aligned Memory Bank**: Warps historical queries (`L_h = 3` frames, top-64 queries/frame) into the current LiDAR frame and decodes joint temporal-spatial context via a 2-layer pre-norm Transformer.
   - **Zero-Initialized Residual Heads & Contrastive Re-ID**: Guarantees lossless initialization from Stage-1 detection while learning temporal quality calibration, bounded box refinement, and 128-D InfoNCE Re-ID embeddings.
   - **Surge-Sway Future Forecasting**: Projects 8-step planar forecasts into hull-aligned surge/sway coordinates with category-conditioned hydrodynamic damping gates.

3. **Module 3 — Inertial-Sea Reference Prior (ISR-Prior)** (`projects/JDT3D/tracking_plugin/models/trackers/hydro_online_lifecycle.py` & `tools/build_ransac_imu_ego_pose.py`):
   - **Gyro-RANSAC Ego-Motion Alignment**: Fuses 100 Hz IMU gyroscope yaw integration with static-landmark (buoys/moored hulls) 2D Procrustes RANSAC for GPS-denied ego-motion compensation.
   - **Hull-Scale Adaptive Two-Stage Hungarian Matching**: Scales association gates to `γ·sqrt(l·w)` with class-specific bounds and blends rotated BEV-GIoU, scale-normalized distance, and Re-ID cosine similarity.
   - **Online 180° Bow-Stern Polarity Rectification & Zero-Coast Gating**: Eliminates consecutive 180° axial heading flips (`1,412 → 0` flips) and prevents blind coasting false positives in open water.

---

## 📊 Main Benchmark Results

### 1. 3D Object Detection on MarineTrack3D Test Split (11,815 frames)

| Method | Modality | mAP₃D (%) | mAP_BEV (%) | mAP_dist (%) | boat | buoy | sailboat | ship | yacht |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PETR | C | 0.53 | 1.24 | 5.82 | 0.00 | 0.00 | 0.00 | 2.66 | 0.00 |
| TransFusion-L | L | 23.99 | 35.17 | 58.29 | 28.28 | 78.25 | 11.92 | 0.05 | 1.46 |
| CenterFormer | L | 38.12 | 44.87 | 51.76 | 43.79 | **82.48** | 31.46 | 27.62 | 5.23 |
| CenterPoint (GN) | L | 48.14 | 56.07 | 69.46 | 44.95 | 76.20 | **31.47** | **46.21** | 41.88 |
| BEVFusion-LC | L+C | 29.01 | 39.91 | 51.99 | 42.75 | 53.33 | 26.43 | 22.54 | 0.00 |
| TransFusion-LC | L+C | 34.69 | 44.08 | 64.44 | 43.15 | 76.84 | 28.58 | 22.85 | 2.05 |
| IS-Fusion | L+C | 23.02 | 35.36 | 55.19 | 28.44 | 77.11 | 7.13 | 2.44 | 0.00 |
| **CenterPoint + ROW-Fusion (Ours)** | L+C | **50.02** | **58.88** | **70.96** | **52.08** | 80.34 | 29.76 | 45.87 | **42.05** |
| JDT3D-L (E2E) | L | 31.46 | 39.59 | 48.28 | 32.76 | 65.22 | 34.17 | 18.81 | 6.31 |
| JDT3D-LC (E2E, Dense LSS) | L+C | 31.41 | 38.33 | 47.20 | 43.36 | 64.01 | **34.68** | 14.15 | 0.86 |
| **Hydro-Track3D-L (Ours, E2E)** | L | 49.84 | **59.06** | 71.21 | 48.42 | 77.81 | 30.73 | 44.02 | **48.23** |
| **Hydro-Track3D-LC (Ours, E2E)** | L+C | **50.35** | 59.00 | **71.34** | **52.55** | **80.71** | 28.61 | **45.25** | 44.62 |

### 2. 3D Multi-Object Tracking on MarineTrack3D Test Split (TBD vs. End-to-End)

| Paradigm / Method | Mod. | Params (M) | AMOTA (%) | AMOTA_C3 (%) | AMOTA_V (%) | MOTA (%) | AMOTP (m) ↓ | IDS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *TBD (CenterPoint + AB3DMOT)* | L | — | 32.43 | 36.36 | 39.21 | 50.33 | — | 1,029 |
| *TBD (CenterPoint + SimpleTrack)* | L | — | 35.31 | 39.16 | 41.96 | 52.29 | — | 620 |
| *TBD (CenterPoint + ByteTrack3D)* | L | — | 34.86 | 38.68 | 41.31 | **52.67** | — | 537 |
| *TBD (CenterPoint + MCTrack)* | L | — | 35.25 | 39.55 | 42.69 | 51.46 | — | 537 |
| MUTR3D / PF-Track (E2E) | C | 37.6 / 47.6 | 0.00 | 0.00 | 0.00 | 0.00 | 3.869 / 4.385 | 13 / 4 |
| MOTR3D-L / PF-Track3D-L (E2E) | L | 12.2 / 22.2 | 0.00 | 0.00 | 0.00 | 0.00 | 3.925 / 2.713 | 876 / 489 |
| JDT3D-L (E2E) | L | 22.79 | 10.87 | 17.88 | 16.94 | 24.27 | 1.061 | 801 |
| JDT3D-LC (E2E, Dense LSS) | L+C | 58.70 | 17.56 | 27.53 | 28.85 | 28.48 | 1.090 | 474 |
| **Hydro-Track3D-L (Ours, E2E)** | L | **11.71** | 35.49 | 39.70 | **43.22** | 52.45 | 0.919 | 436 |
| **Hydro-Track3D-LC (Ours, E2E)** | L+C | 22.16 | **35.89** | **40.31** | 43.12 | 52.06 | **0.898** | **345** |

### 3. Trustworthy Robustness & Optical Corruption Audit (AMOTA %)

| Model | Day | Night | 0–50 m | 50–100 m | >100 m | <4 m | 4–25 m | >25 m | Blackout | 1-Cam | Glare |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| JDT3D-L | 7.92 | 25.70 | 26.96 | 21.39 | 2.31 | 24.92 | 10.69 | 4.97 | 10.87 | 10.87 | 10.87 |
| JDT3D-LC (Dense LSS) | 12.77 | 32.95 | **37.07** | 26.29 | 6.47 | 29.52 | 17.28 | 9.63 | 16.92 | 15.97 | 10.76 |
| Hydro-Track3D-L (Ours) | **33.88** | 38.01 | 33.23 | **37.98** | 27.71 | 42.04 | 32.24 | 33.63 | 35.49 | 35.49 | **35.49** |
| **Hydro-Track3D-LC (Ours)** | 33.79 | **40.24** | 30.81 | 37.78 | **29.99** | **43.33** | **34.17** | **33.78** | **35.99** | **36.03** | 34.24 |

### 4. Cross-Dataset 3D Detection Generalization on LCOD (Moderate 3D AP₄₀ %)

| Method | Mod. | Val mAP₂₅ | Test mAP₂₅ | Val mAP₅₀ | Test mAP₅₀ | Retention (Test/Val) ↑ | Test Blackout mAP₅₀ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DETR3D / BEVFormer | C | 5.29 / 14.89 | 0.01 / 0.00 | 0.78 / 9.82 | 0.00 / 0.00 | 0.0% | — |
| PointPillars / TransFusion-L | L | 22.32 / 43.42 | 5.21 / 27.26 | 16.07 / 18.18 | 1.60 / 5.49 | 10.0% / 30.2% | 1.60 / 5.49 |
| CenterPoint (GN) | L | **60.51** | 36.25 | 44.11 | 14.43 | 32.7% | 14.43 |
| BEVFusion-LC | L+C | 50.18 | 33.35 | 29.41 | 11.16 | 37.9% | 10.83 |
| **ROW-Fusion (Frozen)** | L+C | 60.17 | 40.12 | **46.69** | 20.30 | 43.5% | **17.20** |
| **ROW-Fusion (Joint)** | L+C | 60.06 | **41.81** | 45.78 | **22.01** | **48.1%** | 15.72 |

---

## 🔍 Qualitative & Mechanism Visualizations

<details open>
<summary><b>1. Multi-Scenario 3D Tracking Comparison & Spatially Faithful Grad-CAM++</b></summary>
<p align="center">
  <img src="assets/qual_tracking.jpg" width="96%" alt="Qualitative 3D Tracking Comparison"/>
  <br/>
  <em>5 s 3D tracking comparison across daytime harbor, nighttime glare, and long-range open water.</em>
</p>
<p align="center">
  <img src="assets/gradcam.jpg" width="96%" alt="Grad-CAM++ Feature Faithfulness"/>
  <br/>
  <em>Grad-CAM++ on front stereo features: Hydro-Track3D (ROW-Fusion) focuses strictly on above-waterline vessel hulls while ignoring marina shore roofs and specular reflection streaks.</em>
</p>
</details>

<details>
<summary><b>2. Progressive Optical Failure Resilience & Microscopic Maritime Mechanisms</b></summary>
<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/qual_stress.png" width="100%" alt="Optical Stress Resilience"/>
      <br/><sub>Zero-degradation LiDAR fallback under left-camera dropout and full camera blackout.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/qual_physics.png" width="100%" alt="Cross-FoV Handoff and Polarity Rectification"/>
      <br/><sub>(a) Cross-FoV boundary handoff (0 vs. 15 IDS) and (b) online 180° bow-stern polarity rectification (0 vs. 3 flips).</sub>
    </td>
  </tr>
</table>
</details>

---

## 🛠️ Installation

Hydro-Track3D is implemented as a modular plugin on top of **MMDetection3D v1.4.0** (zero modifications to core `mmdet3d/`).

### 1. Create Environment & Install MMDetection3D v1.4.0

```bash
conda create -n marinetrack3d python=3.10 -y
conda activate marinetrack3d

# Install PyTorch (CUDA 11.8 example; adapt to your GPU driver)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# Install OpenMMLab stack
pip install -U openmim
mim install "mmengine>=0.10.0"
mim install "mmcv>=2.0.0rc4,<2.2.0"
mim install "mmdet>=3.0.0,<3.4.0"

# Clone MMDetection3D v1.4.0
git clone -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
pip install -v -e .
```

### 2. Overlay MarineTrack3D Code & Apply Upstream Project Compatibility Patch

```bash
# Clone MarineTrack3D alongside or into your MMDetection3D root
git clone https://github.com/GuanRunwei/MarineTrack3D.git /tmp/MarineTrack3D

# Copy projects, tools, and patches into mmdetection3d/
cp -r /tmp/MarineTrack3D/projects/* ./projects/
cp -r /tmp/MarineTrack3D/tools/* ./tools/
cp -r /tmp/MarineTrack3D/patches ./patches/

# Apply minimal compatibility patch for MMDet3D v1.4.0 BEVFusion/PETR plugins
git apply patches/mmdet3d_v1.4.0_projects.patch

# Install remaining evaluation & tracking dependencies
pip install -r /tmp/MarineTrack3D/requirements.txt

# Verify installation and module registration
python tools/verify_hydrotrack3d.py
```

---

## 📦 Dataset Preparation

> **Important Distribution Notice**: To respect upstream data licensing, we distribute **ONLY our 3D tracking/detection annotations, clip splits, and Gyro-RANSAC ego-poses** via Google Drive. Researchers must download the raw LiDAR, stereo imagery, IMU, and calibration recordings directly from the official **Pohang Canal Dataset**.

### Step 1: Download Raw Sensor Data (Pohang Canal Dataset)

MarineTrack3D uses sequences **`pohang00`**, **`pohang01`**, **`pohang02`**, and **`pohang03`** from the [Pohang Canal Dataset (Chung et al., IJRR 2023)](https://sites.google.com/view/pohang-canal-dataset/home).

- **Official Website**: https://sites.google.com/view/pohang-canal-dataset/home
- **AWS Open Data Registry**: https://registry.opendata.aws/pohang-canal-dataset
- **Official Instructions & Scripts**: https://github.com/dhchung/pohang_canal_dataset

Using the AWS CLI (no AWS account required with `--no-sign-request`), download `calibration`, `lidar_front` (including `points/` and `imu.txt`), and `stereo` (`left_images/`, `right_images/`, `timestamp.txt`) for sequences `00`–`03`, and extract them into `dataset/00` through `dataset/03`:

```bash
mkdir -p dataset/00 dataset/01 dataset/02 dataset/03

# Example: sync sequences 00-03 from AWS S3 (see dhchung/pohang_canal_dataset for per-archive names)
for seq in 00 01 02 03; do
    aws s3 sync s3://pohang-canal-dataset/pohang${seq} dataset/${seq} --no-sign-request
done

# Extract calibration, lidar_front, and stereo inside each dataset/<seq>/ directory
# so each sequence contains: calibration/, lidar_front/{points/, imu.txt}, stereo/{left_images/, right_images/, timestamp.txt}
```

### Step 2: Download MarineTrack3D Tracking Annotations (Google Drive)

All official MarineTrack3D 9-DoF tracking/detection annotations, clip-level split manifests, and prebuilt MMDetection3D infos with Gyro-RANSAC ego-poses are publicly hosted in our Google Drive release folder:

👉 **[Google Drive Release Folder: `MarineTrack3D_Annotations`](https://drive.google.com/drive/folders/1DCJcoMeBOoOp6_PQm2buhlM_TeX4pGsK)**

| File | Size | Description | Direct Link / `gdown` ID |
| :--- | :---: | :--- | :--- |
| **`MarineTrack3D_Tracking_Annotations.tar.gz`** | 65.6 MB | Official nuScenes-format 9-DoF tracking tables (`splits/tables/tracking/v1.0-{trainval,test}`), detection tables (`v1.0-{train,val,test}`), clip manifests (`clips_manifest.csv`, `split_config.json`), and split scripts | [Download](https://drive.google.com/file/d/1rkIaHuHvHDhirkmkGaKVpa_7Ao5PAbCm/view?usp=drivesdk) (`1rkIaHuHvHDhirkmkGaKVpa_7Ao5PAbCm`) |
| **`MarineTrack3D_MMDet3D_Infos_EgoPoses.tar.gz`** | 25.9 MB | Ready-to-train MMDetection3D pickles (`maritime_infos_{train,val,test}.pkl`, all 80,277 frames) with Gyro-RANSAC `lidar2global` & `ego_vel` already injected + `ego_poses_ransac_imu.npz` | [Download](https://drive.google.com/file/d/1Fdfnhs_A7OqknR5ER98QlboHQozkgFn4/view?usp=drivesdk) (`1Fdfnhs_A7OqknR5ER98QlboHQozkgFn4`) |
| **`SHA256SUMS.txt`** | 218 B | SHA-256 verification checksums for both archives | [Download](https://drive.google.com/file/d/1ESq1YkSPHDXndqNbu8Bbkl4DceRljluj/view?usp=drivesdk) (`1ESq1YkSPHDXndqNbu8Bbkl4DceRljluj`) |
| **`README_ANNOTATIONS.txt`** | 4.0 KB | Standalone schema, statistics, and license summary | [Download](https://drive.google.com/file/d/1NfzW7TmgW_IH7cH7Z7OmlCmtOz_fClcS/view?usp=drivesdk) (`1NfzW7TmgW_IH7cH7Z7OmlCmtOz_fClcS`) |

Download via CLI with `gdown`, verify checksums, and extract into `dataset/`:

```bash
pip install gdown
mkdir -p dataset && cd dataset

# Download both archives and checksums
gdown 1rkIaHuHvHDhirkmkGaKVpa_7Ao5PAbCm -O MarineTrack3D_Tracking_Annotations.tar.gz
gdown 1Fdfnhs_A7OqknR5ER98QlboHQozkgFn4 -O MarineTrack3D_MMDet3D_Infos_EgoPoses.tar.gz
gdown 1ESq1YkSPHDXndqNbu8Bbkl4DceRljluj -O SHA256SUMS.txt

# Verify integrity
sha256sum -c SHA256SUMS.txt

# Extract into dataset/
tar -xzf MarineTrack3D_Tracking_Annotations.tar.gz
tar -xzf MarineTrack3D_MMDet3D_Infos_EgoPoses.tar.gz
cd ..
```

### Step 3: Expected Directory Layout

After Steps 1–2 and point compaction (Step 4), your `dataset/` directory should match:

```text
mmdetection3d/
└── dataset/
    ├── 00/                                  # Raw Pohang Canal seq 00 (daytime)
    │   ├── calibration/{extrinsics.json, intrinsics.json}
    │   ├── lidar_front/{points/*.bin, imu.txt}
    │   └── stereo/{left_images/*.png, right_images/*.png, timestamp.txt}
    ├── 01/                                  # Raw Pohang Canal seq 01 (nighttime)
    ├── 02/                                  # Raw Pohang Canal seq 02 (daytime)
    ├── 03/                                  # Raw Pohang Canal seq 03 (daytime)
    ├── points4/                             # Generated in Step 4 (compact float32 N×4 scans)
    │   └── {00,01,02,03}/<timestamp>.bin
    ├── splits/                              # From MarineTrack3D_Tracking_Annotations.tar.gz
    │   ├── manifests/{clips_manifest.csv, split_config.json}
    │   ├── tables/
    │   │   ├── tracking/{v1.0-trainval, v1.0-test}/*.json
    │   │   └── detection/{v1.0-train, v1.0-val, v1.0-test}/*.json
    │   ├── tracking/{trainval.txt, test.txt}
    │   ├── detection/{train.txt, val.txt, test.txt}
    │   └── ood_nightshift/
    └── infos/                               # From MarineTrack3D_MMDet3D_Infos_EgoPoses.tar.gz
        └── detection/
            ├── maritime_infos_train.pkl
            ├── maritime_infos_val.pkl
            ├── maritime_infos_test.pkl
            └── ego_poses_ransac_imu.npz
```

### Step 4: Compact LiDAR Point Clouds & Optional Info Rebuild

Raw Pohang Canal `lidar_front/points/*.bin` files are padded `131072×7` float32 buffers (~75% zeros). Compact them once into `(N, 4)` float32 `(x, y, z, intensity)` scans (~6× faster I/O, referenced directly by `maritime_infos_*.pkl`):

```bash
python tools/compact_maritime_points.py --workers 32
```

*(Optional)* If you prefer rebuilding the MMDetection3D `.pkl` infos and Gyro-RANSAC ego-poses from scratch directly from the nuScenes-format JSON tables and `imu.txt`:

```bash
python tools/create_maritime_infos_from_tables.py --verify 300
python tools/build_ransac_imu_ego_pose.py
```

### Coordinate & Box Conventions

- **Reference Frame**: Front Ouster OS1-128 LiDAR coordinate frame.
- **MMDet3D Info Boxes**: 9-DoF vector `[x, y, z_bottom, l, w, h, yaw, pitch, roll]` with box origin `(0.5, 0.5, 0.0)` (`MaritimeDataset` slices the first 7 or 9 DoF automatically).
- **nuScenes-Format JSON Tables**: `translation` is geometric center `[x, y, z]`, `size` is `[w, l, h]`, `rotation` is `wxyz` quaternion, and `instance_token` links persistent trajectories across frames.
- **Pohang Calibration Order**: Quaternions in `dataset/<seq>/calibration/extrinsics.json` follow **ROS `xyzw` order** (`sensor → body`), so `lidar2cam = inv(T_body_cam) @ T_body_lidar`.

---

## 🚀 Training & Evaluation

### Stage 1: Single-Frame 3D Detection & ROW-Fusion

**1. Train GroupNorm CenterPoint LiDAR Base (80 epochs, 8 GPUs):**
```bash
bash tools/dist_train.sh \
    projects/Maritime3D/configs/gn_centerpoint_voxel01_maritime-bench-80e.py 8 \
    --work-dir work_dirs/bench_gn_cp_80e
```

**2. Train Single-Frame CenterPoint + ROW-Fusion (8 epochs, initialized from Stage-1 LiDAR base):**
```bash
bash tools/dist_train.sh \
    projects/JDT3D/configs/tpami_suite/cp_rowfusion_maritime-bench.py 8 \
    --work-dir work_dirs/cp_rowfusion_s1
```

**Evaluate standalone 3D detection baselines** (e.g., CenterPoint, ROW-Fusion, BEVFusion-LC, TransFusion-LC, IS-Fusion, CenterFormer, PETR):
```bash
bash tools/dist_test.sh \
    projects/JDT3D/configs/tpami_suite/cp_rowfusion_maritime-bench.py \
    work_dirs/cp_rowfusion_s1/best_Maritime_mAP3D_epoch_*.pth 8
```

### Stage 2: End-to-End Hydro-Track3D Training & Evaluation

**1. Train Hydro-Track3D-L (LiDAR-only, 11.71M params, 3-frame clips):**
```bash
bash tools/dist_train_jdt3d.sh \
    projects/JDT3D/configs/tpami_suite/hydro_track3d_v3_l_f3.py 8 \
    --work-dir work_dirs/hydro_track3d_l
```

**2. Train Hydro-Track3D-LC (Multimodal flagship, 22.16M params, 3-frame clips):**
Update `load_from` in `hydro_track3d_v3_lc_f3.py` (or pass `--cfg-options load_from=...`) to point to your converged Stage-1 `cp_rowfusion_s1` checkpoint, then run:
```bash
bash tools/dist_train_jdt3d.sh \
    projects/JDT3D/configs/tpami_suite/hydro_track3d_v3_lc_f3.py 8 \
    --work-dir work_dirs/hydro_track3d_lc \
    --cfg-options load_from=work_dirs/cp_rowfusion_s1/epoch_8.pth
```

**3. Evaluate Hydro-Track3D & Run Full TPAMI Diagnostic Breakdown:**
```bash
bash tools/dist_test_jdt3d.sh \
    projects/JDT3D/configs/tpami_suite/hydro_track3d_v3_lc_f3.py \
    work_dirs/hydro_track3d_lc/epoch_4.pth 8 \
    --work-dir work_dirs/hydro_track3d_lc_eval

# Detailed breakdown: Day/Night, Range (0-50 / 50-100 / >100 m), Hull Scale (<4 / 4-25 / >25 m),
# In-FoV / Out-FoV AMOTA, fixed @2m & BEV-IoU AMOTA, and 180-deg flip audit
python tools/analyze_tpami_preds.py \
    work_dirs/hydro_track3d_lc_eval/tracking_preds.pkl \
    --out-json work_dirs/hydro_track3d_lc_eval/tpami_breakdown.json
```

### Optical Sensor Corruption Stress Tests

Evaluate zero-retraining test-time robustness under all six maritime optical fault modes (`blackout_all`, `drop_left`, `drop_right`, `waterline_glare`, `dark_exposure`, `gaussian_noise`):

```bash
for CORRUPT in blackout_all drop_left drop_right waterline_glare dark_exposure gaussian_noise; do
    bash tools/dist_test_jdt3d.sh \
        projects/JDT3D/configs/tpami_suite/hydro_track3d_v3_lc_f3.py \
        work_dirs/hydro_track3d_lc/epoch_4.pth 8 \
        --work-dir work_dirs/stress_${CORRUPT} \
        --cfg-options model.test_corrupt=${CORRUPT}
done
```

### Tracking-by-Detection (TBD) 9-Tracker Benchmark

Run all 9 public 3D trackers (`AB3DMOT`, `CenterPoint-Track`, `SimpleTrack`, `ByteTrack3D`, `Poly-MOT`, `MCTrack`, `GNN-PMB`, `OptiPMB`, `Fast-Poly`) under unified Gyro-RANSAC ego-motion compensation:

```bash
python tools/run_tbd_benchmark.py --detectors all --methods all --workers 8
```

### Cross-Dataset Generalization on LCOD

Download the raw [Lake Constance Obstacle Detection (LCOD) Dataset](https://kondata.uni-konstanz.de/) (Griesser et al., ICRA 2024), place it under `dataset/lcod/`, and train/evaluate Stage-1 GroupNorm CenterPoint and ROW-Fusion:

```bash
# 1. Train LiDAR-only CenterPoint on LCOD
bash tools/dist_train.sh projects/Maritime3D/configs/lcod/centerpoint_lcod.py 8

# 2. Train ROW-Fusion (Joint or Frozen) on LCOD
bash tools/dist_train.sh projects/Maritime3D/configs/lcod/cp_rowfusion_lcod.py 8
bash tools/dist_train.sh projects/Maritime3D/configs/lcod/cp_rowfusion_lcod_frozen.py 8
```

---

## 📁 Repository Structure

```text
MarineTrack3D/
├── assets/                                   # Paper figures and qualitative visualizations
├── patches/
│   └── mmdet3d_v1.4.0_projects.patch         # Minimal upstream patch for MMDet3D v1.4.0 plugins
├── projects/
│   ├── Maritime3D/
│   │   ├── maritime3d/                       # ROW-Fusion, MaritimeDataset/Metric, LCODDataset/Metric, baselines
│   │   └── configs/                          # Stage-1 detector configs (MarineTrack3D & LCOD)
│   └── JDT3D/
│       ├── tracking_plugin/
│       │   ├── models/trackers/              # HydroTrack3DV3, SurgeSwayQueryReasoner, HydroOnlineQueryTracker
│       │   ├── datasets/                     # MaritimeTrackingDataset & multi-frame pipelines
│       │   └── evaluation/metrics/           # Scale-adaptive MaritimeTrackingMetric (AMOTA/MOTA/IDS)
│       └── configs/tpami_suite/              # All TPAMI main, ablation, fusion, and E2E baseline configs
├── tools/
│   ├── compact_maritime_points.py            # Compact raw 131072×7 Pohang scans to (N, 4) float32
│   ├── create_maritime_infos_from_tables.py  # Build MMDet3D info pickles from nuScenes-format JSON tables
│   ├── build_ransac_imu_ego_pose.py          # Gyro-RANSAC 6-DoF ego-pose estimation & injection
│   ├── train_jdt3d.py / test_jdt3d.py        # Multi-frame end-to-end training & evaluation entry points
│   ├── dist_train_jdt3d.sh / dist_test_jdt3d.sh
│   ├── run_tbd_benchmark.py                  # Unified 6-detector × 9-tracker TBD evaluation suite
│   ├── analyze_tpami_preds.py                # Fine-grained regime breakdown & 180° flip audit
│   ├── bootstrap_maritime_ci.py              # Clip-level bootstrap confidence intervals
│   ├── dataset_splits/                       # Clip-level split generation & integrity verification
│   └── verify_hydrotrack3d.py                # Sanity verification script
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 📝 Citation

If you find **MarineTrack3D**, **Hydro-Track3D**, or **ROW-Fusion** helpful in your research, please consider citing our work as well as the upstream **Pohang Canal Dataset** (and **LCOD** if using the cross-dataset configs):

```bibtex
@article{guan2026marinetrack3d,
  title   = {MarineTrack3D: Benchmarking Trustworthy 3D Joint Detection and Tracking with Hydrodynamic Priors on Dynamic Water Surfaces},
  author  = {Guan, Runwei and Liang, Shaofeng and Ding, Guanhua and Sun, Xiaolou and Wu, Dongming and Liu, Daizong and Zhu, Xiaohui and Sun, Wanjie and Ding, Henghui and Yue, Xiangyu and Liu, Ryan Wen and Xiong, Hui},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI) Submission},
  year    = {2026}
}

@article{chung2023pohang,
  title   = {Pohang Canal Dataset: A Multimodal Maritime Dataset for Autonomous Navigation in Restricted Waters},
  author  = {Chung, Dongha and Kim, Jonghwi and Lee, Changyu and Kim, Jinwhan},
  journal = {The International Journal of Robotics Research (IJRR)},
  volume  = {42},
  number  = {12},
  pages   = {1104--1114},
  year    = {2023}
}

@inproceedings{griesser2024enhancing,
  title     = {Enhancing Inland Water Safety: The Lake Constance Obstacle Detection Benchmark},
  author    = {Griesser, Dennis and Franz, Matthias O. and Umlauf, Georg},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2024}
}
```

---

## 📄 License & Acknowledgements

- **Source Code**: Released under the [Apache License 2.0](LICENSE).
- **MarineTrack3D Annotations**: Released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license, matching the upstream Pohang Canal Dataset terms.
- **Acknowledgements**: Built upon [OpenMMLab MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [JDT3D](https://github.com/cheong-s/JDT3D), and the raw sensor recordings of the [Pohang Canal Dataset](https://sites.google.com/view/pohang-canal-dataset/home) and [LCOD](https://kondata.uni-konstanz.de/). We sincerely thank the authors of these open-source projects for their contributions to the community.
