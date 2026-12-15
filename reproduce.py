"""Train or evaluate the selected RFCNet configuration for each dataset."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
PRESETS = {
    'market1501': ('.5', '.15', 'rfcnet-market1501-final.pt'),
    'msmt17': ('.5', '.15', 'rfcnet-msmt17-final.pt'),
    'mars': ('.4', '.1', 'rfcnet-mars-final.pth.tar'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'evaluate'))
    parser.add_argument('dataset', choices=PRESETS)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--info', type=Path, help='MARS metadata directory')
    parser.add_argument('--mask-root', type=Path)
    parser.add_argument('--keypoints', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpus', help='Comma-separated CUDA device IDs')
    args = parser.parse_args()
    training = args.mode == 'train'
    video = args.dataset == 'mars'
    gpus = args.gpus or ('0,1' if training and video else '0')
    devices = gpus.split(',')
    if len(devices) != (2 if training and video else 1) or len(set(devices)) != len(devices) or not all(
            item.isdecimal() for item in devices):
        parser.error('MARS training requires two distinct GPU IDs. Other presets use one GPU.')
    if training and (args.mask_root is None or args.keypoints is None):
        parser.error('Training requires --mask-root and --keypoints')
    if video and args.info is None:
        parser.error('MARS requires --info')
    if training and args.checkpoint:
        parser.error('The training presets start from ImageNet initialization')
    margin, smoothing, filename = PRESETS[args.dataset]
    output = args.output or PROJECT / 'runs' / f'{args.dataset}-{args.mode}'
    checkpoint = args.checkpoint or PROJECT / 'weights' / filename
    if not training and not checkpoint.is_file():
        parser.error(f'Checkpoint missing: {checkpoint}')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpus
    command = [sys.executable, '-u']
    if video:
        if training:
            command += ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2']
        command += [str(PROJECT / 'video/main.py'), '--dataset', 'mars',
                    '--root', str(args.root.resolve()), '--info', str(args.info.resolve()),
                    '--gpu_devices', gpus, '--save_dir', str(output.resolve())]
        if training:
            command += ['--train_batch', '64', '--max_epoch', '160', '--seq_len', '4',
                        '--sampled_frames', '--eval_step', '10', '--seed', '1',
                        '--lr', '0.0003', '--stepsize', '40', '80', '120']
        else:
            command += ['--evaluate', '--all_frames', '--resume', str(checkpoint.resolve())]
    else:
        command += [str(PROJECT / 'main.py'), args.dataset, '--root', str(args.root.resolve()),
                    '--simple-reid', '--output', str(output.resolve())]
        if training:
            command += ['--supervision', 'full', '--batch-size', '64', '--epochs', '60',
                        '--lr', '0.00035', '--seed', '0', '--warmup-epochs', '0',
                        '--eval-every', '10']
        else:
            command += ['--evaluate', '--checkpoint', str(checkpoint.resolve())]
    if training:
        command += ['--mask-root', str(args.mask_root.resolve()), '--keypoints',
                    str(args.keypoints.resolve()), '--assignment-weight', '0.05',
                    '--margin', margin, '--label-smoothing', smoothing]
    subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
