# RFCNet

Reimplementation of [Feature Completion for Occluded Person Re-Identification](https://arxiv.org/abs/2106.12733) for image and video person ReID. The training presets use foreground masks and keypoint targets. Evaluation uses RGB inputs.

## Final models

| Dataset | Checkpoint |
| --- | --- |
| Market-1501 | [`rfcnet-market1501-final.pt`](https://github.com/blueblue272/OccludedReID-RFCnet/releases/download/v1.0.0/rfcnet-market1501-final.pt) |
| MSMT17 | [`rfcnet-msmt17-final.pt`](https://github.com/blueblue272/OccludedReID-RFCnet/releases/download/v1.0.0/rfcnet-msmt17-final.pt) |
| MARS | [`rfcnet-mars-final.pth.tar`](https://github.com/blueblue272/OccludedReID-RFCnet/releases/download/v1.0.0/rfcnet-mars-final.pth.tar) |

Place the checkpoints in `weights/`. The evaluation command loads the final
checkpoint for the selected dataset automatically. Use `--checkpoint PATH`
to load it from another location.

## Setup

The experiments used Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1. Use a Linux CUDA environment for the two-GPU MARS DDP preset.

```bash
python -m pip install -r requirements.txt
```

- Market-1501 uses `bounding_box_train/`, `query/` and `bounding_box_test/`.
- MSMT17 uses the same three directories with filenames such as `0000_c12_0033.jpg` for the reported result. The loader also supports the MSMT17 V1 manifest layout.
- MARS uses `bbox_train/` and `bbox_test/`. Pass the directory containing `train_name.txt`, `test_name.txt`, `tracks_train_info.mat`, `tracks_test_info.mat` and `query_IDX.mat` with `--info`.

## Training

```bash
python reproduce.py train market1501 --root /data/Market-1501 --gpus 0 \
  --mask-root /annotations/market-masks --keypoints /annotations/market-keypoints.json

python reproduce.py train msmt17 --root /data/MSMT17 --gpus 0 \
  --mask-root /annotations/msmt-masks --keypoints /annotations/msmt-keypoints.json

python reproduce.py train mars --root /data/MARS --info /data/MARS/info --gpus 0,1 \
  --mask-root /annotations/mars-masks --keypoints /annotations/mars-keypoints.json
```

## Evaluation

```bash
python reproduce.py evaluate market1501 --root /data/Market-1501 --gpus 0
python reproduce.py evaluate msmt17 --root /data/MSMT17 --gpus 0
python reproduce.py evaluate mars --root /data/MARS --info /data/MARS/info --gpus 0
```

## Preparing annotations

Use a separate Python 3.10 environment with TensorFlow 2.15, NumPy and Pillow for JPPNet preprocessing. Set `CKPT` to the JPPNet-s2 checkpoint prefix, such as `/models/JPPNet-s2/model.ckpt-205632`. Use `SPLIT=bounding_box_train` for the reported image layouts and `SPLIT=bbox_train` for MARS.

```bash
python tools/generate_part_masks.py --root "$ROOT" --split "$SPLIT" \
  --checkpoint "$CKPT" --output "$MASK_ROOT"
python tools/generate_market_keypoints.py --root "$ROOT" --train-dir "$SPLIT" \
  --vendor tools/jppnet_vendor --checkpoint "$CKPT" --output "$KEYPOINTS" --save-every 1000
```

The masks are indexed PNGs that mirror the relative image paths. Value zero is background. Keypoint JSON maps each relative image path to `[shoulder_y, hip_y, knee_y, knee_x]`. Coordinates are normalized to `[0, 1)`, with `-1` marking missing values. MARS preprocessing supports sharding via `--shards` and `--shard` for masks and `--start` and `--limit` with separate output files for keypoints.

## Occluded-DukeMTMC-VideoReID

[Occluded-DukeMTMC-VideoReID](./Occluded-DukeMTMC-VideoReID/) is a dataset for video-based person re-identification under occlusion. This repository provides the Query and Gallery lists and occlusion annotations at both the tracklet and frame levels. Because the DukeMTMC dataset has been withdrawn, we do not distribute the original data.

### Dataset statistics

| Split | Identities | Tracklets | Frames |
| --- | ---: | ---: | ---: |
| Query | 661 | 661 | 39,526 |
| Gallery | 1,110 | 2,636 | 281,114 |

### Annotation files

| File | Description |
| --- | --- |
| [`query.list`](./Occluded-DukeMTMC-VideoReID/query.list) | Image paths for the Query set |
| [`gallery.list`](./Occluded-DukeMTMC-VideoReID/gallery.list) | Image paths for the Gallery set |
| [`track_annotations.csv`](./Occluded-DukeMTMC-VideoReID/track_annotations.csv) | Tracklet-level occlusion annotations |
| [`frame_annotations.csv`](./Occluded-DukeMTMC-VideoReID/frame_annotations.csv) | Frame-level occlusion annotations |

#### 1. Query and Gallery lists

Each line contains one relative image path in the format `person_id/track_id/filename.jpg`. For example,

```text
0019/2208/0019_C1_F0001_X51233.jpg
```

The Gallery includes all Query tracklets. For each query, exclude Gallery tracklets that show the same person and were recorded by the same camera.

#### 2. Tracklet-level annotations

`track_annotations.csv` contains one row for each of the 2,636 tracklets.

| Field | Description |
| --- | --- |
| `pid` | Person ID |
| `track_id` | Tracklet ID |
| `frames` | Total number of frames in the tracklet |
| `denominator` | Number of valid frames used to calculate the occlusion ratio |
| `occluded` | Number of occluded frames among the valid frames |

The percentage of occluded frames in a tracklet is `100 × occluded / denominator`.

#### 3. Frame-level annotations

`frame_annotations.csv` contains 65,136 records with two fields, `filename` and `label`. The label indicates how much of the person's body is occluded in the frame.

| Label | Occluded area |
| ---: | --- |
| -1 | Unknown |
| 0 | No occlusion |
| 1 | (0%, 10%] |
| 2 | (10%, 20%] |
| 3 | (20%, 30%] |
| 4 | (30%, 40%] |
| 5 | (40%, 50%] |
| 6 | (50%, 60%] |
| 7 | (60%, 70%] |
| 8 | (70%, 80%] |
| 9 | (80%, 90%] |
| 10 | (90%, 100%] |

The 51 frames labeled `-1` all belong to the Gallery. None are in the Query set. We exclude these frames from occlusion statistics.

All 39,526 Query frames have valid frame-level annotations. In the Gallery, 1,072 tracklets have valid frame-level annotations and the remaining 1,564 have tracklet-level annotations only.

### Updated occlusion statistics

We miscalculated the Query percentages reported in Table 1 of the [original paper](https://arxiv.org/abs/2106.12733), possibly because we used an incorrect denominator. The corrected statistics are presented below.

**Table 1. Distribution of Query tracklets by percentage of occluded frames.**

| Occluded frames (%) | Tracklets | Published | Recomputed |
| --- | ---: | ---: | ---: |
| 0% | 0 | 0.0% | 0.0% |
| (0%, 30%] | 1 | 0.0% | 0.2% |
| (30%, 40%] | 8 | 1.1% | 1.2% |
| (40%, 50%] | 14 | 2.1% | 2.1% |
| (50%, 60%] | 27 | 4.0% | 4.1% |
| (60%, 70%] | 58 | 8.4% | 8.8% |
| (70%, 80%] | 95 | 13.8% | 14.4% |
| (80%, 90%] | 228 | 33.2% | 34.5% |
| (90%, 100%] | 230 | 33.4% | 34.7% |

Of the 39,526 Query frames, 33,517 are occluded and 6,009 are unoccluded. The distribution of occluded area among the occluded frames matches the Query values in Table 2 of the paper.

Using the same rounding adjustment for the final bin, the Gallery distributions match the published values in both Table 1 and Table 2.

## Citation

```bibtex
@article{hou2022rfcnet,
  author = {Hou, Ruibing and Ma, Bingpeng and Chang, Hong and Gu, Xinqian and Shan, Shiguang and Chen, Xilin},
  title = {Feature Completion for Occluded Person Re-Identification},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year = {2022},
  volume = {44},
  number = {9},
  pages = {4894--4912},
}
```
