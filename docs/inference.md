# In-the-wild Inference

## 2D Pose

Please use [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose#quick-start) to extract the 2D keypoints for your video first. We use the *Fast Pose* model trained on *Halpe* dataset ([Link](https://github.com/MVIG-SJTU/AlphaPose/blob/master/docs/MODEL_ZOO.md#halpe-dataset-26-keypoints)).

Note: Currently we only support single person. If your video contains multiple person, you may need to use the [Pose Tracking Module for AlphaPose](https://github.com/MVIG-SJTU/AlphaPose/tree/master/trackers) and set `--focus` to specify the target person id.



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

### Input Joint Format and Normalization

`infer_wild_mesh.py` (via `WildDetDataset` in [lib/data/dataset_wild.py](../lib/data/dataset_wild.py) and `MeshRegressor` in [lib/model/model_mesh.py](../lib/model/model_mesh.py)) expects tensors of shape `(B, F, 17, 3)` containing **2D** H36M keypoints `(x, y, confidence)`. Channel `2` stores detection confidence in `[0, 1]`; 3D `(x, y, z)` coordinates are unsupported as `MeshRegressor` inputs.

By default (`--pixel` omitted), `WildDetDataset` applies `crop_scale` ([lib/utils/utils_data.py](../lib/utils/utils_data.py)) with `scale_range=[1, 1]`: across all keypoints with nonzero confidence in the sequence, it centers `(x, y)` at `[(xmin+xmax)/2, (ymin+ymax)/2]`, divides both axes uniformly by `max(xmax-xmin, ymax-ymin)/2.0`, and clips to `[-1, 1]`. Normalizing `x` and `y` independently to `[-1, 1]` distorts the human aspect ratio and degrades SMPL mesh predictions. Passing `--pixel` centers `(x, y)` at `[w/2, h/2]` and divides both axes uniformly by `min(w, h)/2.0`.







