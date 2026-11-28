# In-the-wild Inference

## 2D Pose

Please use [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose#quick-start) to extract the 2D keypoints for your video first. We use the *Fast Pose* model trained on *Halpe* dataset ([Link](https://github.com/MVIG-SJTU/AlphaPose/blob/master/docs/MODEL_ZOO.md#halpe-dataset-26-keypoints)).

Note: Currently we only support single person. If your video contains multiple person, you may need to use the [Pose Tracking Module for AlphaPose](https://github.com/MVIG-SJTU/AlphaPose/tree/master/trackers) and set `--focus` to specify the target person id.

### Expected JSON Format

`infer_wild.py` and `infer_wild_mesh.py` read `--json_path` using `read_input` in [lib/data/dataset_wild.py](../lib/data/dataset_wild.py). The file must be a top-level JSON array of detection objects ordered by frame; wrapper dictionaries such as `{"annotations": [...]}` fail during iteration. Each object requires:

- `keypoints`: a flat list of 78 numbers (`26 * 3`, `[x0, y0, score0, ..., x25, y25, score25]`) giving pixel coordinates and detection confidence for the 26 Halpe body keypoints (`0: Nose` through `25: RHeel`). Visible joints require nonzero `score` values (use `1.0` if confidence scores are unavailable, since `crop_scale` ignores joints with `score == 0`). Skeletons with 17 joints (such as COCO) fail in `halpe2h36m`, which indexes up to joint `19` (`Hip`).
- `idx`: integer tracking ID for the target person (required when passing `--focus <id>`).

```json
[
  {
    "image_id": "0.jpg",
    "idx": 1,
    "keypoints": [
      256.0, 455.2, 0.9, 258.4, 452.1, 0.9, 264.3, 448.9, 0.9,
      269.8, 457.3, 0.9, 301.2, 450.6, 0.9, 272.2, 496.7, 0.9,
      333.0, 473.6, 0.9, 259.8, 527.6, 0.9, 360.9, 497.1, 0.9,
      254.8, 496.0, 0.9, 375.5, 638.1, 0.9, 320.8, 609.3, 0.9,
      365.1, 593.7, 0.9, 323.9, 698.6, 0.9, 357.8, 632.9, 0.9,
      329.5, 797.6, 0.9, 388.9, 688.9, 0.9, 260.0, 430.0, 0.9,
      290.0, 470.0, 0.9, 342.0, 601.0, 0.9, 325.0, 810.0, 0.9,
      392.0, 705.0, 0.9, 330.0, 812.0, 0.9, 396.0, 707.0, 0.9,
      322.0, 800.0, 0.9, 386.0, 692.0, 0.9
    ]
  }
]
```



## 3D Pose

| ![pose_1](https://github.com/motionbert/motionbert.github.io/blob/main/assets/pose_1.gif?raw=true) | ![pose_2](https://raw.githubusercontent.com/motionbert/motionbert.github.io/main/assets/pose_2.gif) |
| ------------------------------------------------------------ | ------------------------------------------------------------ |


1. Please download the checkpoint [here](https://1drv.ms/f/s!AvAdh0LSjEOlgT67igq_cIoYvO2y?e=bfEc73) and put it to `checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/`.
1. Run the following command to infer from the extracted 2D poses:
```bash
python infer_wild.py \
--vid_path <your_video.mp4> \
--json_path <alphapose-results.json> \
--out_path <output_path>
```



## Mesh

| ![mesh_1](https://raw.githubusercontent.com/motionbert/motionbert.github.io/main/assets/mesh_1.gif) | ![mesh_2](https://github.com/motionbert/motionbert.github.io/blob/main/assets/mesh_2.gif?raw=true) |
| ------------------------------------------------------------ | ----------- |

1. Please download the checkpoint [here](https://1drv.ms/f/s!AvAdh0LSjEOlgTmgYNslCDWMNQi9?e=WjcB1F) and put it to `checkpoint/mesh/FT_MB_release_MB_ft_pw3d/`
2. Please prepare data following [here](https://github.com/Walter0807/MotionBERT/blob/main/docs/mesh.md#data).
3. Run the following command to infer from the extracted 2D poses:
```bash
python infer_wild_mesh.py \
--vid_path <your_video.mp4> \
--json_path <alphapose-results.json> \
--out_path <output_path> \
--ref_3d_motion_path <3d-pose-results.npy> # Optional, use the estimated 3D motion for root trajectory.
```







