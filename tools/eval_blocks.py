"""Memory-bounded retrieval metrics for large query and gallery splits."""
import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def distance_blocks(queries, gallery, distance):
    if distance == 'cosine':
        gallery = F.normalize(gallery, dim=1)
    elif distance == 'euclidean':
        gallery_norm = gallery.square().sum(dim=1)
    else:
        raise ValueError(f"Unsupported retrieval distance: {distance}")
    for query in queries.split(128):
        query = query.to(gallery.device)
        if distance == 'cosine':
            values = -(F.normalize(query, dim=1) @ gallery.T)
        else:
            values = query.square().sum(dim=1, keepdim=True) + gallery_norm - 2 * (query @ gallery.T)
        yield values.cpu().numpy()


def evaluate_blocks(blocks, q_pids, g_pids, q_camids, g_camids):
    first_hits = np.zeros(len(g_pids), dtype=np.int64)
    average_precision = 0.0
    valid = 0
    index = 0
    for block in blocks:
        for order in np.argsort(block, axis=1):
            same_id = g_pids[order] == q_pids[index]
            same_camera = g_camids[order] == q_camids[index]
            positions = np.flatnonzero(same_id[~(same_id & same_camera)])
            index += 1
            if positions.size == 0:
                continue
            first_hits[positions[0]] += 1
            average_precision += (np.arange(1, positions.size + 1) / (positions + 1)).mean()
            valid += 1
    if index != len(q_pids):
        raise ValueError("Distance blocks and query IDs have different lengths")
    if not valid:
        raise ValueError("No query identity has a cross-camera gallery match")
    if valid < index:
        print(f"{index - valid} query imgs do not have groundtruth.")
    return first_hits.cumsum() / valid, average_precision / valid
