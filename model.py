"""Region feature completion (RFC) for image and video person ReID."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, ResNet50_Weights


def cosine_matrix(values):
    unit = F.normalize(values, dim=-1)
    return unit @ unit.transpose(-1, -2)


class RegionCompletion(nn.Module):
    def __init__(self, channels, height, width, temporal, foreground, keypoints):
        super().__init__()
        self.appearance = nn.Linear(channels, 3, bias=False)
        self.position = nn.Sequential(nn.Linear(4, channels), nn.ReLU(), nn.Linear(channels, 3))
        self.encode = nn.Linear(channels, channels)
        self.decode = nn.Linear(channels, channels)
        self.update = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.update.weight)
        self.foreground = nn.Conv2d(channels, 1, 1) if foreground else None
        self.gate = nn.Linear(channels, channels) if temporal else None
        if self.gate is not None:
            nn.init.uniform_(self.gate.weight, 0, 1 / channels)
            nn.init.zeros_(self.gate.bias)
        self.keypoint_reduce = nn.Conv2d(channels, 16, 1) if keypoints else None
        if keypoints:
            self.vertical = nn.Linear(16 * height, 3 * height)
            self.horizontal = nn.Linear(16 * width, width)

    def partition(self, frames, targets):
        count, _, height, width = frames.shape
        if self.keypoint_reduce is None:
            fixed = [height // 4 - 1, height // 2 - 1, 3 * height // 4 - 1, width // 2 - 1]
            cuts = torch.tensor(fixed, device=frames.device).expand(count, -1)
        else:
            reduced = self.keypoint_reduce(frames)
            vertical = self.vertical(reduced.mean(-1).flatten(1)).reshape(count, 3, height)
            horizontal = self.horizontal(reduced.mean(-2).flatten(1))
            cuts = torch.cat((vertical.argmax(-1), horizontal.argmax(-1)[:, None]), dim=1)
        loss = frames.new_zeros(())
        if self.keypoint_reduce is not None and targets is not None:
            sizes = targets.new_tensor([height, height, height, width])
            valid = targets >= 0
            labels = (targets * sizes).long().clamp_min(0).minimum(sizes.long() - 1)
            losses = torch.stack([F.cross_entropy(logit, label, reduction='none')
                                  for logit, label in zip((*vertical.unbind(dim=1), horizontal), labels.T)], dim=1)
            loss = (losses * valid).sum() / valid.sum().clamp_min(1)
        y = torch.arange(height, device=frames.device)[None, :, None]
        x = torch.arange(width, device=frames.device)[None, None, :]
        shoulder, hip, knee = cuts[:, :3].sort(dim=1).values.unbind(dim=1)
        shoulder, hip, knee = [cut[:, None, None] for cut in (shoulder, hip, knee)]
        left = x <= cuts[:, 3, None, None]
        top = (y <= shoulder).expand(-1, -1, width)
        torso = ((y > shoulder) & (y <= hip)).expand_as(top)
        thigh = (y > hip) & (y <= knee)
        shin = y > knee
        regions = torch.stack((top, torso, thigh & left, thigh & ~left, shin & left, shin & ~left), dim=1)
        return regions.flatten(2).to(frames.dtype), loss

    def forward(self, clips, masks=None, keypoints=None, auxiliary=True, regularize=True):
        batch, time, channels, height, width = clips.shape
        frames = clips.flatten(0, 1)
        regions, keypoint_loss = self.partition(frames, keypoints)
        foreground_loss = frames.new_zeros(())
        weights = regions
        if self.foreground is not None:
            logits = self.foreground(frames)
            weights = weights * logits.flatten(2).sigmoid()
            if masks is not None:
                target = F.interpolate(masks[:, None].float(), (height, width), mode='nearest')
                foreground_loss = F.binary_cross_entropy_with_logits(logits, target.gt(0).float())
        appearance = F.normalize(weights, p=1, dim=2) @ frames.flatten(2).transpose(1, 2)

        # Region center and span in normalized coordinates.
        grid_y = torch.arange(height, device=frames.device, dtype=frames.dtype) / height
        grid_x = torch.arange(width, device=frames.device, dtype=frames.dtype) / width
        grid = torch.stack(torch.meshgrid(grid_y, grid_x, indexing='ij'), dim=-1).reshape(-1, 2)
        support = regions.reshape(-1, 6, height, width).bool()
        span = torch.stack((support.any(-1).sum(-1) / height, support.any(-2).sum(-1) / width), dim=-1)
        position = torch.cat((F.normalize(regions, p=1, dim=2) @ grid, span), dim=-1)

        appearance_assignment = self.appearance(appearance).softmax(-1)
        position_assignment = self.position(position).softmax(-1)
        assignment = (appearance_assignment + position_assignment) / 2
        encoding = F.normalize(assignment, p=1, dim=1)
        clusters = self.encode(encoding.transpose(1, 2) @ appearance)
        completed = appearance + self.decode(assignment @ clusters)

        if self.gate is not None and time > 1:
            temporal = completed.reshape(batch, time, 6, channels).transpose(1, 2)
            scores = temporal @ temporal.transpose(-1, -2)
            same_frame = torch.eye(time, device=frames.device, dtype=torch.bool)
            context = scores.masked_fill(same_frame, -torch.inf).softmax(-1) @ temporal
            gate = F.linear(temporal, self.gate.weight.relu(), self.gate.bias).sigmoid()
            completed = (gate * temporal + (1 - gate) * context).transpose(1, 2).reshape_as(completed)

        raster = regions.transpose(1, 2) @ completed
        output = frames + self.update(raster.transpose(1, 2).reshape_as(frames))
        if not self.training or not auxiliary:
            return output.reshape_as(clips), None

        if not regularize:
            zero = frames.new_zeros(())
            return output.reshape_as(clips), torch.stack((keypoint_loss, foreground_loss, zero, zero))
        # Keep the retrieval path differentiable. L_a updates only its assignment head.
        appearance_target = appearance.detach()
        regularized_assignment = self.appearance(appearance_target).softmax(-1)
        appearance_loss = (cosine_matrix(regularized_assignment)
                           - cosine_matrix(appearance_target)).abs().sum((1, 2)).mean()
        distance = torch.cdist(position[..., :2], position[..., :2])
        position_loss = (cosine_matrix(position_assignment) - (1 - 2 * distance)).abs().sum((1, 2)).mean()
        return output.reshape_as(clips), torch.stack((keypoint_loss, foreground_loss, appearance_loss, position_loss))


class RFCNet(nn.Module):
    def __init__(self, classes, video, foreground=False, keypoints=False, pretrained=True,
                 res4_stride=1, simple_reid=False, regularize=True):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone.layer4[0].conv2.stride = (res4_stride, res4_stride)
        backbone.layer4[0].downsample[0].stride = (res4_stride, res4_stride)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                                  backbone.layer1, backbone.layer2)
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4
        self.rfc2 = RegionCompletion(512, 32, 16, video, foreground, keypoints)
        self.rfc3 = RegionCompletion(1024, 16, 8, video, foreground, keypoints)
        self.neck = nn.BatchNorm1d(2048)
        self.regularize = regularize
        self.classifier = nn.Linear(2048, classes, bias=simple_reid) if classes is not None else None
        if self.classifier is not None and simple_reid:
            nn.init.normal_(self.classifier.weight, std=.001)
            nn.init.zeros_(self.classifier.bias)

    def features(self, clips, masks=None, keypoints=None, auxiliary=False):
        batch, time = clips.shape[:2]
        if masks is not None:
            masks = masks.flatten(0, 1)
        if keypoints is not None:
            keypoints = keypoints.flatten(0, 1)
        frames = self.stem(clips.flatten(0, 1)).unflatten(0, (batch, time))
        frames, first = self.rfc2(frames, masks, keypoints, auxiliary, self.regularize)
        frames = self.stage3(frames.flatten(0, 1)).unflatten(0, (batch, time))
        frames, second = self.rfc3(frames, masks, keypoints, auxiliary, self.regularize)
        frames = self.stage4(frames.flatten(0, 1))
        features = frames.mean((-2, -1)).reshape(batch, time, 2048).mean(1)
        return self.neck(features), first, second

    def forward(self, clips, masks=None, keypoints=None):
        embedding, first, second = self.features(clips, masks, keypoints, auxiliary=self.training)
        if not self.training:
            return embedding
        return self.classifier(embedding), embedding, first + second
