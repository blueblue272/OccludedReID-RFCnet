"""Export four normalized RFCNet partition labels from JPPNet-s2 pose heatmaps."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf


MEAN = np.array([104.00698793, 116.66876762, 122.67891434], dtype=np.float32)
FLIP = [5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 15, 14, 13, 12, 11, 10]
JOINTS = [12, 13, 2, 3, 1, 4]


def build_graph(vendor):
    sys.path.insert(0, str(vendor))
    from backbone import JPPNetModel
    from LIP_model import parsing_refine, pose_net, pose_refine

    image = tf.placeholder(tf.float32, (None, None, 3))
    pair = tf.stack((image, tf.reverse(image, [1])))
    image_size = tf.shape(image)[:2]
    predictions = []
    for index, resolution in enumerate((384, 288, 480)):
        with tf.variable_scope(tf.get_variable_scope(), reuse=bool(index)):
            resized = tf.image.resize_images(pair, (resolution, resolution))
            network = JPPNetModel({'data': resized}, is_training=False, n_classes=20)
            parsing = network.layers['fc1_human']
            pose, pose_features = pose_net(network.layers['res4b22_relu'], 'fc1_pose')
            refined_pose, refined_features = pose_refine(pose, parsing, pose_features, 'fc2_pose')
            refined_parsing, _ = parsing_refine(
                parsing, pose, network.layers['res5d_branch2b_parsing'], 'fc2_parsing')
            final_pose, _ = pose_refine(refined_pose, refined_parsing, refined_features, 'fc3_pose')
        predictions.append(tf.image.resize_nearest_neighbor(final_pose, image_size))
    both = tf.add_n(predictions) / len(predictions)
    restored = tf.reverse(tf.gather(both[1], FLIP, axis=-1), [1])
    return image, tf.gather((both[0] + restored) / 2, JOINTS, axis=-1)


def normalized_labels(heatmaps):
    height, width, joints = heatmaps.shape
    scores = heatmaps.reshape(-1, joints)
    indices = np.where(np.isfinite(scores), scores, -np.inf).argmax(axis=0)
    valid = scores[indices, np.arange(joints)] > 0
    rows, columns = np.divmod(indices, width)
    y = (rows + .5) / height
    x = (columns + .5) / width

    def bilateral(values, start):
        pair = values[start:start+2][valid[start:start+2]]
        return float(pair.mean()) if pair.size else -1.

    return [bilateral(y, 0), bilateral(y, 2), bilateral(y, 4), bilateral(x, 4)]


def write(labels, output):
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(labels, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--vendor', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--train-dir', default='bounding_box_train')
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--start', type=int, default=0, help='First index in the sorted frame list')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error('--save-every must be positive')
    paths = sorted((args.root / args.train_dir).rglob('*.jpg'))
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error('--start must be nonnegative and --limit must be positive')
    stop = None if args.limit is None else args.start + args.limit
    paths = paths[args.start:stop]
    if not paths:
        raise ValueError(f'No training images found in {args.root / args.train_dir}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    labels = json.loads(args.output.read_text()) if args.output.is_file() else {}
    pending = [path for path in paths if path.relative_to(args.root).as_posix() not in labels]
    if not pending:
        print(f'Already generated {len(labels)}/{len(paths)} labels', flush=True)
        return
    tf.disable_v2_behavior()
    inputs, outputs = build_graph(args.vendor)
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as session:
        tf.train.Saver().restore(session, str(args.checkpoint))
        for index, path in enumerate(pending, 1):
            with Image.open(path) as source:
                bgr = np.asarray(source.convert('RGB'), dtype=np.float32)[..., ::-1] - MEAN
            maps = session.run(outputs, feed_dict={inputs: bgr})
            labels[path.relative_to(args.root).as_posix()] = normalized_labels(maps)
            if index == 1 or index % args.save_every == 0 or index == len(pending):
                write(labels, args.output)
            if index == 1 or index % 100 == 0 or index == len(pending):
                print(f'{len(labels)}/{len(paths)} labels, latest {path.name}', flush=True)


if __name__ == '__main__':
    main()
