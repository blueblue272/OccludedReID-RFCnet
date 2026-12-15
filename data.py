"""Dataset adapters with paired RGB and training annotations."""
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import RandomErasing
from torchvision.transforms import functional as TF

from utils.images import Market1501, MSMT17
from utils.mars import Mars


SIZE = (256, 128)
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def dataset_split(name, root, info):
    if name == 'mars':
        dataset = Mars(root=str(root), info=str(info))
        return dataset.train, dataset.query, dataset.gallery, dataset.num_train_pids
    dataset = {'market1501': Market1501, 'msmt17': MSMT17}[name](root=str(root))
    return (
        [((path,), pid, camera) for path, pid, camera in dataset.train],
        [((path,), pid, camera) for path, pid, camera in dataset.query],
        [((path,), pid, camera) for path, pid, camera in dataset.gallery],
        dataset.num_train_pids,
    )


class ReIDClips(Dataset):
    def __init__(self, records, root, video, training=False, all_frames=False,
                 mask_root=None, keypoints_path=None, simple_reid=False):
        self.records = records
        self.root = root
        self.video = video
        self.training = training
        self.simple_reid = simple_reid
        self.mask_root = mask_root
        self.keypoints = json.loads(keypoints_path.read_text()) if keypoints_path else None
        self.clips = [(index, start) for index, (frames, _, _) in enumerate(records)
                      for start in range(0, len(frames), 64)] if all_frames else None

    def __len__(self):
        return len(self.clips) if self.clips is not None else len(self.records)

    def sample(self, index):
        if self.clips is not None:
            track, start = self.clips[index]
            return track, self.records[track][0][start:start + 64]
        frames = self.records[index][0]
        if not self.video:
            return index, frames
        if not self.training:
            return index, [frames[min(i * max(1, len(frames) // 4), len(frames) - 1)] for i in range(4)]
        stride = min(8, max(1, (len(frames) - 1) // 3))
        start = random.randrange(max(1, len(frames) - 3 * stride))
        return index, [frames[min(start + i * stride, len(frames) - 1)] for i in range(4)]

    def __getitem__(self, index):
        track, frames = self.sample(index)
        height, width = SIZE
        resized = SIZE
        crop_y = crop_x = 0
        if self.training and self.simple_reid and random.random() < .5:
            resized = round(height * 1.125), round(width * 1.125)
            crop_x = round(random.uniform(0, resized[1] - width))
            crop_y = round(random.uniform(0, resized[0] - height))
        flip = self.training and (torch.rand(1).item() if self.simple_reid else random.random()) < .5
        erase = self.training and random.random() < .5
        images, masks, keypoints = [], [], []
        rectangle = None
        for path in map(Path, frames):
            with Image.open(path) as source:
                image = source.convert('RGB')
            size = image.size
            image = TF.resize(image, resized, TF.InterpolationMode.BILINEAR)
            if resized != SIZE:
                image = TF.crop(image, crop_y, crop_x, height, width)
            if flip:
                image = TF.hflip(image)
            tensor = TF.normalize(TF.to_tensor(image), MEAN, STD)
            if erase:
                if rectangle is None:
                    if self.simple_reid:
                        rectangle = simple_erasing(tensor)
                    else:
                        rectangle = RandomErasing.get_params(tensor, (.02, .4), (.3, 1 / .3), [.4914, .4822, .4465])
                if rectangle is not None:
                    y, x, h, w, value = rectangle
                    tensor = TF.erase(tensor, y, x, h, w, value)
            images.append(tensor)
            relative = path.relative_to(self.root).as_posix()
            if self.mask_root is not None:
                mask_path = self.mask_root / Path(relative).with_suffix('.png')
                with Image.open(mask_path) as mask:
                    if mask.mode not in ('P', 'L') or mask.size != size:
                        raise ValueError(f'Invalid indexed mask: {mask_path}')
                    mask = TF.resize(mask, resized, TF.InterpolationMode.NEAREST)
                    if resized != SIZE:
                        mask = TF.crop(mask, crop_y, crop_x, height, width)
                    if flip:
                        mask = TF.hflip(mask)
                    labels = torch.from_numpy(np.array(mask, dtype=np.uint8))
                if rectangle is not None and (h, w) != SIZE:
                    labels[y:y+h, x:x+w] = 0
                masks.append(labels)
            if self.keypoints is not None:
                coords = torch.tensor(self.keypoints[relative], dtype=torch.float32)
                if coords.shape != (4,) or not ((coords == -1) | ((coords >= 0) & (coords < 1))).all():
                    raise ValueError(f'Expected 4 normalized coordinates or -1 for {relative}')
                if resized != SIZE:
                    mapped = (coords * coords.new_tensor([resized[0]] * 3 + [resized[1]])
                              - coords.new_tensor([crop_y] * 3 + [crop_x])) / coords.new_tensor(
                                  [height] * 3 + [width])
                    coords = mapped.masked_fill((coords < 0) | (mapped < 0) | (mapped >= 1), -1)
                if flip and coords[-1] >= 0:
                    coords[-1] = min(1 - coords[-1], 1 - torch.finfo(coords.dtype).eps)
                keypoints.append(coords)
        clip = torch.stack(images)
        if not self.training:
            return clip, track
        return (clip, self.records[track][1],
                torch.stack(masks) if masks else torch.empty(0, dtype=torch.uint8),
                torch.stack(keypoints) if keypoints else torch.empty(0))


def simple_erasing(image):
    _, height, width = image.shape
    for _ in range(100):
        area = random.uniform(.02, .4) * height * width
        aspect = random.uniform(.3, 1 / .3)
        h, w = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
        if w < width and h < height:
            top = random.randint(0, height - h)
            left = random.randint(0, width - w)
            value = image.new_tensor([.4914, .4822, .4465]).reshape(3, 1, 1)
            return top, left, h, w, value
    return None
