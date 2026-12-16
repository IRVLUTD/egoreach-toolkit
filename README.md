# EgoREACH Toolkit

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/downloads/) [![PyTorch 2.11 | 2.5.1](https://img.shields.io/badge/PyTorch-2.11%20%7C%202.5.1-EE4C2C.svg)](https://pytorch.org/) [![CUDA 12.8 | 12.4](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.4-76B900.svg)](https://developer.nvidia.com/cuda-toolkit/) [![Apache-2.0 License](https://img.shields.io/badge/License-Apache--2.0-3DA639.svg)](./LICENSE)

---

<div align=center>
  <H2>EgoREACH: A Real-World Egocentric Dataset of Actions, Camera Trajectories, and 3D Hand Poses at Work</H2>
  <p>Jikai Wang*, Tianrui Wang*, Justin Yue, Bowen Wen, Ziqian Wang,<br>Kuan Fang, Hang Qiu, Xiaochen Liu, Yu Xiang</p>
  <p><sub>* equal contribution</sub></p>
  <a href="https://arxiv.org/abs/2612.17667">
    <img src="https://img.shields.io/badge/paper-arXiv-B31B1B">
  </a>
  <a href="https://irvlutd.github.io/EgoREACH/">
    <img src="https://img.shields.io/badge/project-website-green">
  </a>
  <br><br>
  <img src="assets/egoreach_teaser.jpg" alt="EgoREACH: workplace examples, metric camera and hand motion, and atomic-action annotations" width="100%">
  <p><b>Everyday work in EgoREACH.</b> Workplace examples, metric camera and hand motion, and atomic-action annotations.</p>
</div>

---

<h2>Contents</h2>

- [EgoREACH Toolkit](#egoreach-toolkit)
  - [StereoREACH Annotation Pipeline](#stereoreach-annotation-pipeline)
  - [Installation](#installation)
  - [Usage](#usage)
    - [0. Prepare an episode](#0-prepare-an-episode)
    - [1. Metric Depth by Fast-FoundationStereo](#1-metric-depth-by-fast-foundationstereo)
    - [2. Camera Trajectory by DROID-W](#2-camera-trajectory-by-droid-w)
    - [3. Hand Detection by WiLoR](#3-hand-detection-by-wilor)
    - [4. Hand Pose Estimation by WiLoR](#4-hand-pose-estimation-by-wilor)
    - [5. Hand Identification](#5-hand-identification)
    - [6. Shape + Pose Graph Optimization](#6-shape--pose-graph-optimization)
    - [7. World Temporal Graph Optimization](#7-world-temporal-graph-optimization)
    - [8. Preview Rendering (Optional)](#8-preview-rendering-optional)
    - [Load the poses](#load-the-poses)
  - [License](#license)
  - [Citation](#citation)

## StereoREACH Annotation Pipeline

<p align="center">
  <img src="assets/stereoreach_pipeline.png" alt="StereoREACH: input, hand branch, camera branch, the two graph optimizations and the output" width="100%">
</p>

StereoREACH annotates metric camera and hand motion automatically. The camera branch (blue) estimates metric depth and the camera trajectory; the hand branch (green) detects, poses and identifies the camera wearer's hands; two graph optimizations (orange) fit MANO hands to both views and then over time in the world frame. In the graphs, circles are variables and squares are factors.

The pipeline annotates one episode at a time: a rectified stereo video pair with its calibration and frame timestamps, and optionally the IMU stream ([episode format](docs/episode_format.md)). Each step is a script in `pose_annotation/` that reads the episode directory and writes its result into it:

| Step | Block in the figure  | Script                        | Model                 | Output                                                                           |
| ---- | -------------------- | ----------------------------- | --------------------- | -------------------------------------------------------------------------------- |
| 01   | Metric Depth         | `01_ffs_stereo_depth.py`      | Fast-FoundationStereo | `ffs_stereo_depth.mkv`: stereo disparity of every frame                          |
| 02   | Camera Trajectory    | `02_droidw_camera_pose.py`    | DROID-W               | `droidw_camera_pose.npz`: metric camera poses, gravity-aligned with the IMU      |
| 03   | Hand Detector        | `03_wilor_hand_detection.py`  | WiLoR's hand detector | `wilor_hand_detection.npz`: every hand in both views                             |
| 04   | Hand Poser           | `04_wilor_hand_pose.py`       | WiLoR                 | `wilor_hand_pose.npz`: a MANO hand for every detected hand                       |
| 05   | Hand Identifier      | `05_hand_tracks.py`           |                       | `hand_tracks.npz`: the camera wearer's left and right hand, cut into clips       |
| 06   | Shape + Pose Graph   | `06_mano_stereo_fit.py`       | MANO                  | `mano_stereo_fit.npz`: a metric MANO hand per frame, fitted to both views        |
| 07   | World Temporal Graph | `07_mano_world_temporal.py`   | MANO                  | `hand_pose.npz`: the final 3D hand poses, optimized over time in the world frame |
| 08   | Optional preview     | `08_pose_teaser_rendering.py` | MANO                  | `pose_teaser.mp4` and `pose_teaser_stills.jpg`: hand overlays and a 3D view      |

The upstream models are git submodules under `modules/`. The pipeline uses three Python environments. Steps 06–08 import manotorch from its checkout using the WiLoR environment. [docs/episode_format.md](docs/episode_format.md) describes the inputs and every output.

## Installation

See [INSTALL.md](INSTALL.md) for system requirements, environment setup and model downloads.

## Usage

Each step is a script in `pose_annotation/` that takes an episode directory, reads the earlier outputs from it and writes its own output into it. After preparing an episode (step 0), run all steps at once:

```bash
bash scripts/run_episode.sh $EPISODE   # --no-preview skips step 8
```

or run them one by one, in order, as below.

### 0. Prepare an episode

Download the demo episode (254 MB: face-blurred stereo videos, calibration, timestamps and IMU data) into `data/`:

```bash
mkdir -p data && curl -L https://utdallas.box.com/shared/static/awlds16tyghr2ptwfkig4e15sirwlwvu.tar | tar -x -C data
EPISODE=data/demo_episode
```

To annotate your own recording, arrange it as below ([episode format](docs/episode_format.md)) and set `EPISODE` to its directory:

```
<episode>/
  stereo_left.mp4      rectified left video (the reference view)
  stereo_right.mp4     rectified right video, frame-synchronised with the left one
  calib.yaml           rectified intrinsics, stereo baseline, and the IMU extrinsic and time shift
  timestamps.jsonl     capture time of every video frame
  imu.jsonl            IMU samples (optional)
```

### 1. Metric Depth by Fast-FoundationStereo

```bash
.venvs/fast-foundationstereo/bin/python pose_annotation/01_ffs_stereo_depth.py $EPISODE
```

![Left image and its metric depth from Fast-FoundationStereo](assets/usage/01_metric_depth.jpg)

### 2. Camera Trajectory by DROID-W

```bash
.venvs/droid-w/bin/python pose_annotation/02_droidw_camera_pose.py $EPISODE
```

![The metric camera trajectory from DROID-W, coloured by time](assets/usage/02_camera_trajectory.jpg)

### 3. Hand Detection by WiLoR

```bash
.venvs/wilor/bin/python pose_annotation/03_wilor_hand_detection.py $EPISODE
```

![Hand boxes, handedness and 2D keypoints in both views](assets/usage/03_hand_detection.jpg)

### 4. Hand Pose Estimation by WiLoR

```bash
.venvs/wilor/bin/python pose_annotation/04_wilor_hand_pose.py $EPISODE
```

![WiLoR's MANO hand for every detection in both views](assets/usage/04_hand_pose.jpg)

### 5. Hand Identification

```bash
.venvs/wilor/bin/python pose_annotation/05_hand_tracks.py $EPISODE
```

![The wearer's left and right hand among all detected hands, and their clips over the episode](assets/usage/05_hand_identification.jpg)

### 6. Shape + Pose Graph Optimization

```bash
.venvs/wilor/bin/python pose_annotation/06_mano_stereo_fit.py $EPISODE
```

![Orbit around the metric MANO hands fitted to both views, in the stereo-depth point cloud](assets/usage/06_shape_pose_graph.gif)

### 7. World Temporal Graph Optimization

```bash
.venvs/wilor/bin/python pose_annotation/07_mano_world_temporal.py $EPISODE
```

![Final hand poses in the world with the head and wrist paths](assets/usage/07_world_temporal_graph.jpg)

### 8. Preview Rendering (Optional)

```bash
.venvs/wilor/bin/python pose_annotation/08_pose_teaser_rendering.py $EPISODE
```

![Preview video: MANO hands over the left video and a 3D view of the world](assets/usage/08_pose_teaser.gif)

The output of each step is listed in the [table above](#stereoreach-annotation-pipeline). Every script lists its options with `--help`; for a quick test, pass the same `--limit N` to steps 1–4.

### Load the poses

Step 7 writes the final hand and head (camera) poses to `hand_pose.npz`, one row per frame:

```python
import numpy as np

poses = np.load("data/demo_episode/hand_pose.npz")
R_c2w, t_c2w = poses["R_c2w"], poses["t_c2w"]  # (T, 3, 3), (T, 3): head (left camera) to world, m
valid = poses["mano_valid"]                    # (T, 2) bool: hand 0 is the wearer's left hand, hand 1 the right
joints_world = poses["joints_world"]           # (T, 2, 21, 3) 3D hand joints in the world, m
joints_cam = poses["joints3d"]                 # (T, 2, 21, 3) the same joints in the left camera, m
mano_pose, mano_betas = poses["mano_pose"], poses["mano_betas"]  # (T, 2, 48) MANO pose, (2, 10) MANO shape
```

With IMU data the world is gravity-aligned (+Z up); without it, the world is the first frame's left camera. [docs/episode_format.md](docs/episode_format.md#hand_posenpz) lists every key and shows how to build the MANO mesh.

## License

The StereoREACH code in this repository is released under the [Apache License 2.0](LICENSE). Third-party code and models are under their own licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The demo episode is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Citation

```bibtex
@article{wang2026egoreach,
  title   = {EgoREACH: A Real-World Egocentric Dataset of Actions, Camera Trajectories, and 3D Hand Poses at Work},
  author  = {Wang, Jikai and Wang, Tianrui and Yue, Justin and Wen, Bowen and Wang, Ziqian and Fang, Kuan and Qiu, Hang and Liu, Xiaochen and Xiang, Yu},
  journal = {arXiv preprint arXiv:2612.17667},
  year    = {2026}
}
```
