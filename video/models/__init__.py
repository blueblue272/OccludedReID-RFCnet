from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from model import RFCNet


class VideoRFCNet(RFCNet):
    def __init__(self, num_classes, pretrained=True, foreground=False, keypoints=False):
        super().__init__(num_classes, video=True, pretrained=pretrained,
                         foreground=foreground, keypoints=keypoints)

    def forward(self, videos, masks=None, keypoints=None):
        embedding, first, second = self.features(
            videos.transpose(1, 2), masks=masks, keypoints=keypoints,
            auxiliary=masks is not None)
        if not self.training:
            return embedding.unsqueeze(-1)
        if masks is not None:
            return self.classifier(embedding), embedding, first + second
        return self.classifier(embedding), embedding
