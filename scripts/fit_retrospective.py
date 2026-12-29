from __future__ import annotations
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from virtual_disembodiment.run_io import atomic_json,read_json,utcnow


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/retrospective.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--kind',choices=['coupled','brain_only','shared_driver','memory_replacement'],default='coupled')
    p.add_argument('--backbone',choices=['causal_transformer','gated_recurrent'],default='causal_transformer')
    p.add_argument('--seed',type=int,default=3101)
    p.add_argument('--learning-rate',type=float,default=3e-5)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--pipeline',choices=['conservative','cardiac_robust'],default='conservative')
    p.add_argument('--task',choices=['forced_simulation','autonomous_forecast'],default='forced_simulation')
    p.add_argument('--context',type=int,default=60)
    p.add_argument('--dimension',type=int,default=256)
    p.add_argument('--layers',type=int,default=8)
    p.add_argument('--scale',choices=['pilot','main'],default='pilot')
    p.add_argument('--loss-weights',type=float,nargs=3,default=(.1,.1,.1))
    p.add_argument('--micro-batch-size',type=int)
    p.add_argument('--wait-for-preprocessing-session')
    args=p.parse_args()
    if not args.output.resolve().is_relative_to(ROOT/'results'):
        p.error('Training outputs must stay inside project results/')
    args.output.mkdir(parents=True,exist_ok=True)
    trial_lock=(args.output/'trial.lock').open('a+')
    try:fcntl.flock(trial_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This trial is already active')
    feature_root=args.run_root/'preprocessing'
    while not (feature_root/'feature-manifest.json').exists():
        if not args.wait_for_preprocessing_session:
            raise SystemExit('Preprocessing has not produced a verified feature manifest')
        probe=subprocess.run(['tmux','list-panes','-t',args.wait_for_preprocessing_session,'-F','#{pane_dead}'],capture_output=True,text=True)
        if probe.returncode or not any(x=='0' for x in probe.stdout.splitlines()):
            raise SystemExit('Preprocessing handle is terminal/missing before feature completion; inspect its log')
        atomic_json(args.output/'status.json',{'state':'WAITING_FOR_LIVE_PREPROCESSING',
                    'pid':os.getpid(),'session':args.wait_for_preprocessing_session,'updated_utc':utcnow()})
        time.sleep(10)
    import torch
    from virtual_disembodiment.training import fit_model
    gpu_lock=Path(os.environ['VIRTUAL_GPU_LOCK']).open('a+')
    atomic_json(args.output/'status.json',{'state':'WAITING_FOR_VIRTUAL_GPU_LEASE','pid':os.getpid(),'updated_utc':utcnow()})
    fcntl.flock(gpu_lock.fileno(),fcntl.LOCK_EX)
    while True:
        free,total=torch.cuda.mem_get_info()
        probe=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
        utilization=int(probe.stdout.splitlines()[0]) if not probe.returncode else None
        if free/total>=.85 and (utilization is None or utilization<10):break
        atomic_json(args.output/'status.json',{'state':'WAITING_FOR_IDLE_GPU','pid':os.getpid(),
                    'free_bytes':free,'total_bytes':total,'gpu_utilization':utilization,'updated_utc':utcnow()})
        time.sleep(20)
    spec={'kind':args.kind,'backbone':args.backbone,'seed':args.seed,'learning_rate':args.learning_rate,
          'weight_decay':args.weight_decay,'pipeline':args.pipeline,'task':args.task,'context_sec':args.context,
          'dimension':args.dimension,'layers':args.layers,'scale':args.scale,'initialization':'scratch',
          'loss_weights':list(args.loss_weights)}
    if any(w<0 for w in args.loss_weights):raise ValueError('Loss coefficients must be nonnegative')
    if args.micro_batch_size is not None:
        if args.micro_batch_size<1:raise ValueError('Micro batch size must be positive')
        spec['micro_batch_size']=args.micro_batch_size
    try:
        fit_model(feature_root,read_json(args.config),spec,args.output)
    except BaseException as error:
        atomic_json(args.output/'status.json',{'state':'FAILED','error':repr(error),'updated_utc':utcnow()})
        raise
    return 0


if __name__=='__main__':raise SystemExit(main())
