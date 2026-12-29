"""Fit one immutable extended-suite specification under the common GPU lease."""
from __future__ import annotations
import argparse
import errno
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from virtual_disembodiment.run_io import atomic_json, read_json, utcnow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/retrospective.json')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.run_root = args.run_root.resolve()
    if not args.output.is_relative_to(ROOT / 'results') or not args.run_root.is_relative_to(ROOT / 'results'):
        parser.error('Run and trial outputs must stay within project results/')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'trial.lock').open('a+')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN):
            raise SystemExit('This trial already has a live lease')
        raise
    import torch
    from virtual_disembodiment.suite_training import fit_suite_model
    gpu_lock = Path(os.environ['VIRTUAL_GPU_LOCK']).open('a+')
    atomic_json(args.output / 'status.json', {'state': 'WAITING_FOR_VIRTUAL_GPU_LEASE', 'pid': os.getpid(), 'updated_utc': utcnow()})
    fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX)
    while True:
        free, total = torch.cuda.mem_get_info()
        probe = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True)
        utilization = int(probe.stdout.splitlines()[0]) if not probe.returncode else None
        if free / total >= .85 and (utilization is None or utilization < 10):
            break
        atomic_json(args.output / 'status.json', {'state': 'WAITING_FOR_IDLE_GPU', 'pid': os.getpid(),
                    'free_bytes': free, 'total_bytes': total, 'gpu_utilization': utilization, 'updated_utc': utcnow()})
        time.sleep(20)
    try:
        fit_suite_model(args.run_root, read_json(args.config), read_json(args.spec), args.output)
    except BaseException as error:
        atomic_json(args.output / 'status.json', {'state': 'FAILED', 'error': repr(error), 'updated_utc': utcnow()})
        raise


if __name__ == '__main__':
    main()
