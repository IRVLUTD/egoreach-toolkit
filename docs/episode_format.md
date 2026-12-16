# Episode format

The pose-annotation pipeline reads one directory per episode. Use the layout below. The commands in [README.md](../README.md#usage) use `data/demo_episode/` as the example directory.

```
<episode>/
  stereo_left.mp4      rectified left video (the reference view)
  stereo_right.mp4     rectified right video
  calib.yaml           rectified stereo calibration, IMU extrinsic and time shift
  timestamps.jsonl     capture time of every video frame
  imu.jsonl            IMU samples (optional)
```

The pipeline writes its outputs into the same directory (see [Outputs](#outputs)).

## Conventions

- **Rectified.** Both videos are already undistorted and stereo-rectified: same pinhole intrinsics `K`, horizontal epipolar lines, the right camera displaced along +x of the left one. The left camera is the reference frame for everything the pipeline produces.
- **Frame-synchronised.** Frame *i* of `stereo_right.mp4` was captured together with frame *i* of `stereo_left.mp4`. Both videos have exactly as many frames as `timestamps.jsonl` has lines.
- **One device clock.** `timestamps.jsonl` and `imu.jsonl` hold integer nanoseconds from the same device clock; its origin does not matter. If the IMU's timestamps lag or lead the cameras' (Kalibr's `timeshift_cam_imu`), leave `imu.jsonl` as recorded and give the offset in `calib.yaml`.
- **Units.** Metres, seconds (nanoseconds in the files), radians.

## `stereo_left.mp4`, `stereo_right.mp4`

Any codec and container PyAV (FFmpeg) can decode; the demo uses H.265 in MP4. 8-bit RGB content, the size given by `image_size` in `calib.yaml`. Capture times come from `timestamps.jsonl`. Steps 04 and 08 use the video's presentation timestamps to seek to individual frames.

## `calib.yaml`

```yaml
image_size: [1920, 1080]        # [width, height] of both videos, px
K:                              # rectified intrinsics shared by both views, px
  - [939.3366, 0.0, 940.4994]
  - [0.0, 938.3284, 536.2875]
  - [0.0, 0.0, 1.0]
baseline_m: 0.063321            # distance between the rectified camera centres, m
T_left_imu:                     # optional, see below
  - [r11, r12, r13, tx]
  - [r21, r22, r23, ty]
  - [r31, r32, r33, tz]
  - [0.0, 0.0, 0.0, 1.0]
timeshift_cam_imu_s: 0.041764   # optional, s, default 0: t_imu = t_cam + timeshift_cam_imu_s
```

`T_left_imu` maps a point from the IMU frame into the **rectified** left camera frame, `X_left = T_left_imu @ X_imu`. If your calibration gives the extrinsic for the raw (unrectified) left camera, such as Kalibr's `T_cam_imu` for `cam0`, compose it with the left rectification rotation `R1` (as returned by OpenCV's `stereoRectify`): `T_left_imu = [[R1, 0], [0, 1]] @ T_raw_left_imu`.

`timeshift_cam_imu_s` is the offset between the two clocks, with Kalibr's sign convention and the value of its `timeshift_cam_imu`: an IMU sample stamped `ts_ns` in `imu.jsonl` was taken at `ts_ns - timeshift_cam_imu_s * 1e9` on the clock of `timestamps.jsonl`.

Both are used only with `imu.jsonl`, to align the camera trajectory with gravity; without `T_left_imu` that alignment is skipped.

## `timestamps.jsonl`

One JSON object per line, one line per video frame, in frame order:

```json
{"frame_idx": 0, "ts_ns": 21839144000}
{"frame_idx": 1, "ts_ns": 21872491000}
```

`frame_idx` counts 0, 1, 2, ... without gaps; `ts_ns` is the capture time of the frame pair (the left camera's), strictly increasing.

## `imu.jsonl` (optional)

One JSON object per IMU sample, in time order:

```json
{"ts_ns": 21820000000, "accel": [2.23, -9.17, -3.03], "gyro": [-0.020, 0.032, 0.001]}
```

`ts_ns` is the time the IMU stamped the sample, uncorrected (see `timeshift_cam_imu_s`). `accel` is specific force in m/s² (about 9.81 in magnitude at rest), `gyro` angular velocity in rad/s, both in the IMU frame that `T_left_imu` refers to. Drop samples the sensor marks as invalid (for example all-zero readings at start-up) rather than writing them.

## Outputs

| File | Step | Content |
|---|---|---|
| `ffs_stereo_depth.mkv` | `pose_annotation/01_ffs_stereo_depth.py` | Stereo disparity for every frame (below) |
| `droidw_camera_pose.npz` | `pose_annotation/02_droidw_camera_pose.py` | Metric pose of the left camera for every frame (below) |
| `wilor_hand_detection.npz` | `pose_annotation/03_wilor_hand_detection.py` | Every hand in both views of every frame (below) |
| `wilor_hand_pose.npz` | `pose_annotation/04_wilor_hand_pose.py` | WiLoR's MANO hand for every detected hand (below) |
| `hand_tracks.npz` | `pose_annotation/05_hand_tracks.py` | Which hands are the wearer's left and right hand, and their clips (below) |
| `mano_stereo_fit.npz` | `pose_annotation/06_mano_stereo_fit.py` | Metric MANO hands fitted to both views, per frame (below) |
| `hand_pose.npz` | `pose_annotation/07_mano_world_temporal.py` | The final hand poses, smoothed over time in the world frame, and the head (camera) poses (below) |
| `pose_teaser.mp4`, `pose_teaser_stills.jpg` | `pose_annotation/08_pose_teaser_rendering.py` (optional) | Preview video and contact sheet with hand overlays, camera trajectory and hands in 3D |

### `ffs_stereo_depth.mkv`

A lossless gray16 FFV1 video with one frame per episode frame. Each pixel stores `round(disparity * 8)`, with `0` meaning no measurement. The disparity is in pixels of the **full-resolution** rectified pair, while the frame is on the grid the model ran at (640x360 for a 1920x1080 pair at the default `--input-long 640`). Pixel centres map onto pixel centres: image pixel `(u, v)` is at grid coordinate `((u + 0.5) * gw / W - 0.5, (v + 0.5) * gh / H - 0.5)`; round it to pick the grid cell. Depth in metres is `fx * baseline_m / disparity`. The file's `EGOREACH` metadata tag holds, as JSON, everything needed to read it back: scale, grid and image size, `fx`, `baseline_m`, the model checkpoint and its settings.

```python
from egoreach.disparity_video import iter_frames, read_meta, to_depth

meta = read_meta("data/demo_episode/ffs_stereo_depth.mkv")
for stored in iter_frames("data/demo_episode/ffs_stereo_depth.mkv"):
    depth_m = to_depth(stored, meta)  # (h, w) float32, NaN where there is no measurement
```

### `droidw_camera_pose.npz`

Camera-to-world poses of the rectified left camera, one per frame, from DROID-W with the stereo depth as its metric depth prior. A point `X_cam` in the left camera frame of frame `i` is at `R_c2w[i] @ X_cam + t_c2w[i]` in the world.

| Key | Shape | Content |
|---|---|---|
| `R_c2w`, `t_c2w` | (N, 3, 3), (N, 3) | rotation, and position in metres |
| `frame_idx`, `ts_ns` | (N,) | frame index and its `timestamps.jsonl` time |
| `keyframe_idx` | (K,) | the frames DROID-W tracked; the others come from its trajectory filler |
| `R_align`, `gravity_aligned` | (3, 3), () | the rotation applied so that gravity is -Z (identity when not aligned) |
| `meta` | JSON string | settings, checkpoint, code versions, gravity statistics |

When gravity estimation succeeds, +Z points up. Step 02 rotates the tracker's world to align it with gravity without adding a separate heading correction. If gravity alignment is skipped or estimation fails, `gravity_aligned` is false and the world stays in the first frame's camera frame. Recover the tracker's original poses with `R_align.T @ R_c2w` and `t_c2w @ R_align`.

### `wilor_hand_detection.npz`

Every hand that WiLoR's detector finds in each frame of both views, whoever it belongs to. Each hand has a box, its handedness, a score and 21 2D keypoints, in full-resolution pixels of its own view. A frame can hold any number of hands, so the hands are stored as rows of flat arrays: `offsets[t, c] = [start, count]` gives the rows of frame `frame_idx[t]` in view `c` (0 = `stereo_left`, 1 = `stereo_right`), in descending score order.

| Key | Shape | Content |
|---|---|---|
| `frame_idx`, `cameras` | (T,), (2,) | frame index; `["stereo_left", "stereo_right"]` |
| `offsets` | (T, 2, 2) int32 | `[start, count]` of each frame's rows in each view |
| `bbox` | (N, 4) float32 | `[x1, y1, x2, y2]` px |
| `score` | (N,) float32 | detection score, at least the run's `min_score` (default 0.45) |
| `is_right` | (N,) bool | handedness |
| `kpts2d` | (N, 21, 3) float32 | `[x, y, confidence]` px per joint: wrist, then thumb, index, middle, ring and little finger, 4 joints each from base to tip |
| `meta` | JSON string | detector checkpoint and settings, Ultralytics version, code versions |

```python
from egoreach.hand_detection import HandDetections

det = HandDetections.load("data/demo_episode/wilor_hand_detection.npz")
rows = det.rows(t, "stereo_left")  # slice into bbox, score, is_right, kpts2d
boxes, right = det.bbox[rows], det.is_right[rows]
```

Hands in the files below: hand 0 is the camera wearer's left hand, hand 1 the right. Joints follow the OpenPose order of `wilor_hand_detection.npz` (wrist, then 4 joints per finger, thumb to little finger); `egoreach/mano.py` has the joint names and MANO's own 16-joint order. MANO poses are 16 x 3 axis-angle rotations (the global orientation, then MANO's 15 finger joints) and shapes 10 betas.

### `wilor_hand_pose.npz`

WiLoR's result for every row of `wilor_hand_detection.npz`: row `r` here is the hand of row `r` there, and `frame_idx`, `offsets`, `bbox`, `score` and `is_right` are copied from it.

| Key | Shape | Content |
|---|---|---|
| `valid` | (N,) bool | WiLoR returned a hand |
| `kpts2d` | (N, 21, 2) float32 | the hand's 21 joints projected into its view, px |
| `mano_pose` | (N, 48) float32 | MANO pose in WiLoR's convention: the right-hand model, with a left hand mirrored |
| `mano_pose_sided` | (N, 48) float32 | the same pose for the hand's own (left or right) MANO model |
| `mano_betas` | (N, 10) float32 | MANO shape |
| `cam_t` | (N, 3) float32 | MANO's origin in the view's camera, m, from WiLoR's crop camera (not metric: one view only) |
| `joints_local` | (N, 21, 3) float32 | MANO joints before `cam_t`, m |
| `meta` | JSON string | checkpoint, settings, code versions |

```python
from egoreach.wilor_pose import HandPoses

poses = HandPoses.load("data/demo_episode/wilor_hand_pose.npz")
cand = poses.candidates()  # the same as (T, 2 views, K, ...) arrays; cand["row"] maps back to rows
```

### `hand_tracks.npz`

Which detected hand is the wearer's left and right hand in each view, and the clips steps 06 and 07 fit. A hand is usable in a frame when both views show it with at least 8 of its joints (one of them a palm joint) inside the image and detector scores of at least 0.7; a clip ends at 10 unusable frames in a row or at a hand cut by the image edge, and clips shorter than 8 frames are dropped.

| Key | Shape | Content |
|---|---|---|
| `frame_idx` | (T,) | frame index |
| `assignment` | (T, 2, 2) int32 | per frame, hand and view (0 = `stereo_left`): the row of `wilor_hand_pose.npz`, -1 where not identified |
| `clip_id` | (T, 2) int32 | the hand's clip, -1 outside every clip |
| `gap_reason` | (T, 2) int8 | 0 for usable frames in retained clips, 5 for usable frames dropped with short clips. See `meta` for all codes |
| `usable` | (T, 2) bool | the frame meets the two-view visibility and confidence thresholds before clip filtering |
| `hard_boundary` | (T, 2) bool | an observed hand is truncated in at least one view, ending any active clip |
| `decision_code`, `association_margin` | (T, 2) | how the identity was decided (codes in `meta`) and by how much |
| `seen_joints`, `seen_palm`, `box_radius` | (T, 2, 2), (T, 2, 2), (T, 2) | joints inside the image per view, palm joints among them, box distance from the image centre (1 = corner) |
| `handedness` | (2,) int8 | each track's handedness by majority vote over its frames (0, 1 expected) |
| `meta` | JSON string | settings, statistics, the clips of each hand |

### `mano_stereo_fit.npz`

One MANO hand per frame and hand inside the clips, fitted to the keypoints of both views; metric, in the rectified left camera. Per hand the shape is fixed over the episode. Frames outside the clips are NaN (or 0 / False).

| Key | Shape | Content |
|---|---|---|
| `valid` | (T, 2) bool | the hand was fitted in this frame |
| `joints3d` | (T, 2, 21, 3) float64 | joints in the left camera, m |
| `wrist` | (T, 2, 3) float64 | the wrist joint in the left camera, m |
| `mano_pose` | (T, 2, 16, 3) float64 | pose for the hand's own MANO model, placed so that its wrist joint is at `wrist` |
| `mano_betas` | (2, 10) | shape per hand |
| `kpts2d_left`, `kpts2d_right` | (T, 2, 21, 2) | the fitted joints projected into each view, px |
| `support_left`, `support_right` | (T, 2, 21) bool | which WiLoR keypoints of each view were fitted |
| `joint_reliability` | (T, 2, 21) float32 | 0 to 1: two-view support, keypoint noise, agreement between the views, disparity, and visibility |
| `object_visibility` | (T, 2, 21) float32 | below 1 where the stereo depth shows the joint hidden behind something for at least 5 frames |
| `rotation_reliability`, `wrist_rotation_reliability`, `position_reliability` | (T, 2, 15), (T, 2), (T, 2) | the reliability of the finger rotations, the hand's orientation and its position |
| `meta` | JSON string | settings and, per hand, reprojection error, jitter, shape and clip statistics |

Further keys are the inputs of step 07 and diagnostics; `pose_annotation/06_mano_stereo_fit.py` lists them.

### `hand_pose.npz`

The final annotation: the wearer's two hands inside the clips, with short gaps filled and gaps between clips bridged where the left view saw the hand; smoothed in the world frame of `droidw_camera_pose.npz`.

| Key | Shape | Content |
|---|---|---|
| `frame_idx` | (T,) | frame index |
| `R_c2w`, `t_c2w` | (T, 3, 3), (T, 3) float32 | the head (left camera) pose in the world, m |
| `K`, `baseline_m` | (3, 3), () | the episode's rectified intrinsics and stereo baseline |
| `mano_valid` | (T, 2) bool | the hand has a pose in this frame |
| `joints3d` | (T, 2, 21, 3) float32 | joints in the rectified left camera, m |
| `joints_world` | (T, 2, 21, 3) float32 | joints in the world, m |
| `mano_pose`, `mano_betas` | (T, 2, 48), (2, 10) | MANO pose with a zero global orientation, and shape, for the hand's own MANO model |
| `mano_cam_R`, `mano_trans` | (T, 2, 3, 3), (T, 2, 3) | rotation and translation that take that MANO hand into the left camera |
| `wrist_position_world`, `wrist_rotation_world`, `finger_rotation_local` | (T, 2, 3), (T, 2, 3), (T, 2, 15, 3) | the same state in the world: wrist position, wrist orientation (axis-angle), finger rotations |
| `state_source` | (T, 2) uint8 | 0 missing, 1 fitted to both views, 2 fitted to the left view only, 3 filled inside a clip, 4 filled between clips |
| `joint_reliability`, `joint_measured_stereo` | (T, 2, 21) | per joint: reliability (0 where nothing was observed) and whether both views saw it |
| `jitter_flag_5frame` | (T, 2) bool | frames in a five-frame window flagged as jitter before smoothing |
| `kpts2d`, `kpts2d_valid` | (T, 2, 2, 21, 2), (T, 2, 2, 21) | the WiLoR keypoints of the wearer's hands that were used, per view and hand |
| `meta` | JSON string | settings and, per hand, clip, bridge and jitter statistics |

```python
import numpy as np
import torch
from egoreach.mano import ManoLayers, mano_local

z = np.load("data/demo_episode/hand_pose.npz")
mano = ManoLayers("cuda")
t, hand = np.flatnonzero(z["mano_valid"][:, 1])[0], 1  # First valid right-hand pose
pose = torch.as_tensor(z["mano_pose"][t, hand][None], device="cuda")
joints, verts = mano_local(mano, torch.as_tensor(z["mano_betas"][hand], device="cuda"), pose[:, :3], pose[:, 3:],
                           torch.tensor([1.0], device="cuda"), want_verts=True)  # -1.0 for the left hand
verts_cam = verts[0].cpu().numpy() @ z["mano_cam_R"][t, hand].T + z["mano_trans"][t, hand]  # the mesh in the left camera
```

### `pose_teaser.mp4` and `pose_teaser_stills.jpg`

Step 08 renders a silent H.264 preview at a constant frame rate derived from the median capture interval. The left panel overlays available MANO meshes on the left video. The right panel shows the camera trajectory and the hands from a fixed world viewpoint. The contact sheet samples up to eight frames from the preview. With `--out path/name.mp4`, the stills are written next to the video as `name_stills.jpg`.
