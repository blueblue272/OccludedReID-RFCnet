"""Generate four-part indexed masks with the official LIP JPPNet-s2 checkpoint."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf
from mask_palette import save_indexed_png

tf.disable_v2_behavior()

# LIP classes grouped into head, upper body, lower body and shoes.
PARTS = np.array([0, 1, 1, 2, 1, 2, 2, 2, 3, 3, 2, 2, 3, 1, 2, 2, 3, 3, 4, 4],
                 dtype=np.uint8)
FLIP = [*range(14), 15, 14, 17, 16, 19, 18]
MEAN = np.array([104.00698793, 116.66876762, 122.67891434], dtype=np.float32)


def build_parser():
    from backbone import JPPNetModel
    from LIP_model import parsing_refine, pose_net, pose_refine

    image = tf.placeholder(tf.float32, (None, None, 3), name="bgr_image")
    pair = tf.stack((image, tf.reverse(image, [1])))
    size = tf.shape(image)[:2]
    outputs = []
    for index, resolution in enumerate((384, 288, 480)):
        with tf.variable_scope(tf.get_variable_scope(), reuse=bool(index)):
            data = tf.image.resize_images(pair, (resolution, resolution))
            net = JPPNetModel({"data": data}, is_training=False, n_classes=20)
            parsing1 = net.layers["fc1_human"]
            pose1, pose_features = pose_net(net.layers["res4b22_relu"], "fc1_pose")
            pose2, _ = pose_refine(pose1, parsing1, pose_features, "fc2_pose")
            parsing2, features = parsing_refine(
                parsing1, pose1, net.layers["res5d_branch2b_parsing"], "fc2_parsing")
            parsing3, _ = parsing_refine(parsing2, pose2, features, "fc3_parsing")
        outputs.extend(tf.image.resize_images(logits, size)
                       for logits in (parsing1, parsing2, parsing3))
    logits = tf.add_n(outputs) / len(outputs)
    flipped = tf.reverse(tf.gather(logits[1], FLIP, axis=-1), [1])
    return image, tf.argmax(logits[0] + flipped, axis=-1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--split", choices=("bounding_box_train", "bbox_train"),
                     default="bounding_box_train")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard", type=int, default=0)
    args = cli.parse_args()
    if not 0 <= args.shard < args.shards:
        cli.error("--shard must be in [0, --shards)")
    if not Path(str(args.checkpoint) + ".index").is_file():
        cli.error("Pass the TensorFlow checkpoint prefix without an extension")
    paths = sorted((args.root / args.split).rglob("*.jpg"))
    if not paths:
        cli.error(f"No JPEG images in {args.root / args.split}")
    paths = paths[args.shard::args.shards]
    pending = []
    for path in paths:
        target = args.output / path.relative_to(args.root).with_suffix(".png")
        if not target.exists():
            pending.append((path, target))
    if args.limit is not None:
        pending = pending[:args.limit]
    if not pending:
        print("No pending masks")
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent / "jppnet_vendor"))
    source, predicted = build_parser()
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as session:
        tf.train.Saver().restore(session, str(args.checkpoint))
        for index, (path, target) in enumerate(pending, 1):
            with Image.open(path) as image:
                bgr = np.asarray(image.convert("RGB"), dtype=np.float32)[..., ::-1] - MEAN
            labels = session.run(predicted, feed_dict={source: bgr})
            target.parent.mkdir(parents=True, exist_ok=True)
            save_indexed_png(Image.fromarray(PARTS[labels]), target)
            if index == 1 or index % 100 == 0 or index == len(pending):
                print(f"{index}/{len(pending)} masks written, latest {target.name}", flush=True)


if __name__ == "__main__":
    main()
