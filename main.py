"""Train and evaluate RFCNet on Market-1501, MSMT17 and MARS."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import dataset_split, ReIDClips
from model import RFCNet
from tools.eval_blocks import distance_blocks, evaluate_blocks
from utils.samplers import RandomIdentitySampler


PROJECT = Path(__file__).resolve().parent
DATASETS = {'market1501': 'Market-1501-v15.09.15', 'msmt17': 'MSMT17', 'mars': 'MARS-v160809'}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--info', type=Path, default=PROJECT / 'info')
    parser.add_argument('--supervision', choices=('rgb', 'full'))
    parser.add_argument('--mask-root', type=Path)
    parser.add_argument('--keypoints', type=Path, help='JSON of normalized shoulder, hip and knee y, and knee x')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--margin', type=float, default=.3)
    parser.add_argument('--lr', type=float, help='initial Adam learning rate')
    parser.add_argument('--warmup-epochs', type=int, default=0)
    parser.add_argument('--label-smoothing', type=float, default=0.)
    parser.add_argument('--simple-reid', action='store_true', help='use the Simple-ReID image protocol')
    parser.add_argument('--assignment-weight', type=float, default=.05)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='one train batch and small real retrieval subset')
    args = parser.parse_args()
    args.video = args.dataset == 'mars'
    args.root = (args.root or PROJECT.parent / 'reid_dataset' / DATASETS[args.dataset]).resolve()
    variant = ('kp' if args.keypoints else 'fixed') + ('-fg' if args.mask_root else '-rgb')
    args.output = args.output or PROJECT / 'runs' / f'{args.dataset}-{variant}'
    args.epochs = args.epochs if args.epochs is not None else (150 if args.video else 60)
    args.batch_size = args.batch_size if args.batch_size is not None else (32 if args.video else 64)
    if args.smoke:
        args.epochs, args.batch_size = 1, 8
    if args.batch_size < 8 or args.batch_size % 4:
        parser.error('batch size must be divisible by 4 and at least 8')
    if min(args.epochs, args.eval_every) < 1 or args.workers < 0:
        parser.error('epochs and eval interval must be positive, with workers >= 0')
    if not np.isfinite(args.assignment_weight) or args.assignment_weight < 0:
        parser.error('--assignment-weight must be finite and nonnegative')
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be finite and positive')
    if args.warmup_epochs < 0:
        parser.error('--warmup-epochs must be nonnegative')
    if not 0 <= args.label_smoothing <= 1:
        parser.error('--label-smoothing must be between 0 and 1')
    if args.simple_reid and args.video:
        parser.error('--simple-reid is for image datasets')
    if args.evaluate and not args.checkpoint:
        parser.error('--evaluate requires --checkpoint')
    if not args.evaluate and args.supervision == 'full' and (not args.mask_root or not args.keypoints):
        parser.error('full supervision requires --mask-root and --keypoints')
    if not args.evaluate and args.supervision == 'rgb' and (args.mask_root or args.keypoints):
        parser.error('rgb supervision does not use annotation paths')
    return args


def triplet(embedding, ids, margin):
    unit = F.normalize(embedding, dim=1)
    distance = 1 - unit @ unit.T
    same = ids[:, None] == ids[None, :]
    positive = distance.masked_fill(~same, -torch.inf).amax(1)
    negative = distance.masked_fill(same, torch.inf).amin(1)
    return (positive - negative + margin).relu().mean()


@torch.inference_mode()
def extract(model, records, args, device, all_frames, loader_options):
    clips = ReIDClips(records, args.root, args.video, all_frames=all_frames)
    loader = DataLoader(clips, batch_size=1 if all_frames else (32 if args.video else 128),
                        **loader_options)
    sums = torch.zeros(len(records), 2048)
    counts = torch.zeros(len(records))
    for images, indices in loader:
        images = images.to(device, non_blocking=True)
        vectors = model(images)
        if args.simple_reid:
            vectors = vectors + model(images.flip(-1))
        vectors = vectors.cpu()
        sums.index_add_(0, indices, vectors)
        counts.index_add_(0, indices, torch.ones_like(indices, dtype=torch.float32))
    return sums / counts[:, None]


def evaluate(model, query, gallery, args, device, all_frames, loader_options):
    model.eval()
    label = '64-frame clips' if all_frames else ('4 frames' if args.video else 'images')
    print(f'Evaluating {label}: {len(query)} queries, {len(gallery)} gallery records', flush=True)
    qf = extract(model, query, args, device, all_frames, loader_options)
    gf = extract(model, gallery, args, device, all_frames, loader_options)
    if args.video:
        gallery = query + gallery
        gf = torch.cat((qf, gf))
    qids, qcameras = np.array([(pid, cam) for _, pid, cam in query]).T
    gids, gcameras = np.array([(pid, cam) for _, pid, cam in gallery]).T
    cmc, mean_ap = evaluate_blocks(distance_blocks(qf, gf, 'cosine'), qids, gids, qcameras, gcameras)
    report = ' '.join(f'Rank-{k}={cmc[k - 1]:.2%}' for k in (1, 5, 10) if k <= len(cmc))
    print(f'{report} mAP={mean_ap:.2%}', flush=True)
    return float(cmc[0] if args.simple_reid else mean_ap)


def smoke_subset(query, gallery):
    first = query[0]
    matches = [row for row in gallery + query[1:] if row[1] == first[1] and row[2] != first[2]]
    if not matches:
        raise ValueError('First smoke query lacks a cross-camera match')
    return [first], [matches[0]] + [row for row in gallery if row[1] != first[1]][:4]


def save(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    args = options()
    torch.manual_seed(args.seed)
    if args.simple_reid:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if not args.cpu and torch.cuda.is_available() else 'cpu')
    loader_options = dict(num_workers=args.workers, pin_memory=device.type == 'cuda')
    train, query, gallery, classes = dataset_split(args.dataset, args.root, args.info)
    if args.smoke:
        query, gallery = smoke_subset(query, gallery)

    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu') if args.checkpoint else None
    model_options = dict(video=args.video, foreground=args.mask_root is not None,
                         keypoints=args.keypoints is not None, simple_reid=args.simple_reid,
                         regularize=args.assignment_weight > 0)
    if state is not None:
        if state['dataset'] != args.dataset:
            raise ValueError('Checkpoint was trained for another dataset')
        saved_options = {'simple_reid': False, 'regularize': True} | state['model_options']
        if not args.evaluate and (saved_options != model_options or
                                  state.get('assignment_weight', .05) != args.assignment_weight):
            raise ValueError('Checkpoint supervision configuration differs from this run')
        model_options = saved_options
        args.simple_reid = saved_options['simple_reid'] or args.simple_reid
    network = RFCNet(classes, **model_options, pretrained=state is None and not args.smoke).to(device)
    if state is not None:
        network.load_state_dict(state['state_dict'])
    model = nn.DataParallel(network) if device.type == 'cuda' and torch.cuda.device_count() > 1 else network
    if args.evaluate:
        evaluate(model, query, gallery, args, device, args.video, loader_options)
        return

    lr, milestones = (.0003, [40, 80, 120]) if args.video else (.00035, [20, 40])
    if args.lr is not None:
        lr = args.lr
    if args.warmup_epochs > min(milestones[0], args.epochs):
        raise ValueError('Warmup must finish by the first LR milestone and within training')
    training_options = dict(warmup_epochs=args.warmup_epochs, label_smoothing=args.label_smoothing)
    print(f'RFCNet configuration: dataset={args.dataset}, batch={args.batch_size}, '
          f'epochs={args.epochs}, lr={lr:g}, milestones={milestones}, margin={args.margin}, '
          f'foreground={model_options["foreground"]}, keypoints={model_options["keypoints"]}, '
          f'simple_reid={args.simple_reid}, warmup_epochs={args.warmup_epochs}, '
          f'label_smoothing={args.label_smoothing:g}', flush=True)
    print(f'Loss: CE + Triplet + 0.1 * keypoints + 0.5 * foreground + '
          f'{args.assignment_weight:g} * (appearance + position)',
          flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(ReIDClips(train, args.root, args.video, training=True,
                                 mask_root=args.mask_root, keypoints_path=args.keypoints,
                                 simple_reid=args.simple_reid),
                        batch_size=args.batch_size, drop_last=True,
                        sampler=RandomIdentitySampler(train, num_instances=4), **loader_options)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=.1)
    first_epoch, best = 1, -1.
    if state is not None:
        if state.get('training_options', dict(warmup_epochs=0, label_smoothing=0.)) != training_options:
            raise ValueError('Checkpoint warmup or label smoothing configuration differs')
        first_epoch, best = state['epoch'] + 1, state['best']
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])

    for epoch in range(first_epoch, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            progress = (epoch - 1) / max(1, args.warmup_epochs - 1) if args.warmup_epochs > 1 else 1.
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group['lr'] = base_lr * (0.01 + 0.99 * progress)
        epoch_lr = optimizer.param_groups[0]['lr']
        model.train()
        steps = 0
        totals = torch.zeros(7, device=device)
        for clips, ids, masks, keypoints in loader:
            if ids.min() == ids.max():
                continue
            clips = clips.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True) if masks.numel() else None
            points = keypoints.to(device, non_blocking=True) if keypoints.numel() else None
            optimizer.zero_grad(set_to_none=True)
            logits, embeddings, auxiliary = model(clips, masks, points)
            kp, fg, appearance, position = auxiliary.reshape(-1, 4).mean(0)
            ce = F.cross_entropy(logits, ids, label_smoothing=args.label_smoothing)
            tri = triplet(embeddings, ids, args.margin)
            loss = ce + tri + .1 * kp + .5 * fg + args.assignment_weight * (appearance + position)
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss, ce, tri, kp, fg, appearance, position)).detach()
            steps += 1
            if args.smoke:
                break
        if not steps:
            raise RuntimeError('No valid training batch was found')
        losses = ' '.join(f'{name}={value:.4f}' for name, value in
                          zip(('loss', 'ce', 'triplet', 'keypoints', 'foreground', 'appearance', 'position'),
                              (totals / steps).tolist()))
        print(f'Epoch {epoch}/{args.epochs}: {losses} lr={epoch_lr:g}', flush=True)
        scheduler.step()
        score = -1.
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            score = evaluate(model, query, gallery, args, device, False, loader_options)
        improved = score > best
        best = max(best, score)
        payload = dict(state_dict=network.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), epoch=epoch, dataset=args.dataset,
                       model_options=model_options, assignment_weight=args.assignment_weight,
                       training_options=training_options, best=best)
        save(payload, args.output / 'last.pt')
        if improved:
            save(payload, args.output / 'best.pt')
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            save(payload, args.output / f'epoch{epoch}.pt')
    if args.video:
        evaluate(model, query, gallery, args, device, True, loader_options)


if __name__ == '__main__':
    main()
