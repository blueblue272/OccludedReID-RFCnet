# RFCNet

Reimplementation of [Feature Completion for Occluded Person Re-Identification](https://arxiv.org/abs/2106.12733) for image and video person ReID. The training presets use foreground masks and keypoint targets. Evaluation uses RGB inputs.

## Final models

| Dataset | Checkpoint |
| --- | --- |
| Market-1501 | `rfcnet-market1501-final.pt` |
| MSMT17 | `rfcnet-msmt17-final.pt` |
| MARS | `rfcnet-mars-final.pth.tar` |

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

@inproceedings{hou2019vrstc,
  author = {Hou, Ruibing and Ma, Bingpeng and Chang, Hong and Gu, Xinqian and Shan, Shiguang and Chen, Xilin},
  title = {VRSTC: Occlusion-Free Video Person Re-Identification},
  booktitle = {CVPR},
  year = {2019},
  pages = {7176--7185},
}
```

## Checkpoint policy

The root trainer writes `last.pt` every epoch. With `--evaluate`, omitting
`--checkpoint` loads that file from the output directory.

For `video/main.py`, the following policy applies.

The trainer keeps numbered checkpoints and updates `last.pth.tar` at each
scheduled save, including the final epoch. Evaluation with `--evaluate`
loads `last.pth.tar` from the run directory unless you specify `--resume`.
Test metrics are for reporting only. They do not determine which weights are saved.
