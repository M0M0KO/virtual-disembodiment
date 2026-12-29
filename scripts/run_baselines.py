"""Real-data statistical comparator search with selection-only ranking and resume."""
from __future__ import annotations
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from virtual_disembodiment.forecast_data import ForecastRecords
from virtual_disembodiment.gaussian_baselines import Persistence,VARX,LinearGaussianStateSpace,evaluate_baseline,load_baseline
from virtual_disembodiment.run_io import atomic_json,atomic_npz,file_hash,object_hash,read_json,require_same_or_new,utcnow
from virtual_disembodiment.training import validation_groups


def baseline_grid():
    yield {'family':'persistence'}
    for order,ridge in itertools.product((1,5,15,60),(1e-4,.01,1.)):
        yield {'family':'VARX','order':order,'ridge':ridge}
    for latent,ridge,radius in itertools.product((4,8,16),(1e-6,.001),(.9,.98)):
        yield {'family':'LDS','latent_dim':latent,'ridge':ridge,'initial_radius':radius,'max_iter':30,'tolerance':1e-4}


def trial_id(spec):
    return spec['family'].lower()+'-'+object_hash(spec)[:12]


def valid_completion(folder,fingerprint):
    path=folder/'completion.json'
    if not path.exists():return None
    result=read_json(path)
    if result['search_spec_sha256']!=fingerprint:raise ValueError('Baseline completion belongs to another frozen search')
    if result['state']=='REJECTED_UNSTABLE':return result
    load_baseline(folder)
    score=read_json(folder/'selection/scores.json')
    if file_hash(folder/'selection/predictions.npz')!=score['prediction_file_sha256']:
        raise ValueError('Baseline prediction checksum mismatch')
    if file_hash(folder/'selection/scores.json')!=result['scores_sha256']:
        raise ValueError('Baseline score checksum mismatch')
    return result


def run_search(run_root,config,output,pipeline='conservative',task='forced_simulation',context=60,common_context=None,workers=4):
    feature_root=run_root/'preprocessing';output.mkdir(parents=True,exist_ok=True)
    manifest=read_json(feature_root/'feature-manifest.json')
    groups=validation_groups(manifest,run_root,config['split']['seed'])
    args={'context':context,'common_context':common_context,'pipeline':pipeline,'task':task}
    development=ForecastRecords(feature_root/'feature-manifest.json',feature_root/'feature-scaling.json',
                         'development',stride=1,**args)
    selection=ForecastRecords(feature_root/'feature-manifest.json',feature_root/'feature-scaling.json',
                         'validation',stride=config['forecast']['evaluation_window_stride_sec'],
                         participant_subset=groups['selection'],**args)
    grid=list(baseline_grid())
    spec={'schema':1,'case':args,'grid':grid,'feature_manifest_sha256':object_hash(manifest),
          'scaling_sha256':file_hash(feature_root/'feature-scaling.json'),'validation_groups_sha256':object_hash(groups),
          'selection_metric':'participant_averaged_neural_CRPS','development_cohort':development.cohort_summary(),
          'selection_cohort':selection.cohort_summary(),'horizon_weights':config['forecast']['horizon_weights'],
          'protected_test_opened':False,'fidelity_participants_used_for_selection':False,
          'implementation_sha256':{f:file_hash(ROOT/'src/virtual_disembodiment'/f) for f in
                            ('gaussian_baselines.py','forecast_data.py','training.py')},
          'runner_sha256':file_hash(__file__)}
    require_same_or_new(output/'search-spec.json',spec);fingerprint=object_hash(spec)
    completed=[]
    for index,trial in enumerate(grid):
        folder=output/trial_id(trial);folder.mkdir(parents=True,exist_ok=True)
        frozen={'search_spec_sha256':fingerprint,'trial':trial}
        require_same_or_new(folder/'fit-spec.json',frozen)
        done=valid_completion(folder,fingerprint)
        if done:completed.append(done);continue
        started=time.monotonic()
        def report(**update):
            value={'state':'SEARCHING','pid':os.getpid(),'updated_utc':utcnow(),
                   'trial':trial,'trial_index':index+1,'trials_total':len(grid),
                   'completed':len(completed),'seconds_this_trial':time.monotonic()-started,**update}
            atomic_json(output/'status.json',value)
        report(phase='fitting')
        try:
            if (folder/'model.json').exists():
                model=load_baseline(folder)
            elif trial['family']=='persistence':model=Persistence.fit(development)
            elif trial['family']=='VARX':model=VARX.fit(development,trial['order'],trial['ridge'])
            else:
                def checkpoint(state):
                    atomic_npz(folder/'em-state.npz',**{k:state[k] for k in ('A','B','C','Q','R')})
                    atomic_json(folder/'em-state.json',{'search_spec_sha256':fingerprint,'history':state['history'],
                                'parameter_sha256':file_hash(folder/'em-state.npz')})
                resume=None
                if (folder/'em-state.json').exists():
                    saved=read_json(folder/'em-state.json')
                    if saved['search_spec_sha256']!=fingerprint or file_hash(folder/'em-state.npz')!=saved['parameter_sha256']:
                        raise ValueError('LDS checkpoint provenance mismatch')
                    with np.load(folder/'em-state.npz',allow_pickle=False) as z:resume={k:z[k].copy() for k in z.files}
                    resume['history']=saved['history']
                model=LinearGaussianStateSpace.fit(development,**{k:v for k,v in trial.items() if k!='family'},workers=workers,
                            progress=lambda row:report(phase='LDS_EM',**row),resume_state=resume,checkpoint=checkpoint)
            model.save(folder);report(phase='selection_predictions')
            score=evaluate_baseline(model,selection,folder/'selection',horizon_weights=config['forecast']['horizon_weights'])
            done={'state':'COMPLETE','trial':trial,'folder':str(folder),'selection_neural_crps':score['neural_crps'],
                  'selection_coverage90':score['coverage90'],'search_spec_sha256':fingerprint,
                  'model_sha256':file_hash(folder/'model.npz'),'scores_sha256':file_hash(folder/'selection/scores.json'),
                  'finished_utc':utcnow(),'elapsed_sec_this_invocation':time.monotonic()-started}
        except (FloatingPointError,np.linalg.LinAlgError) as error:
            # Numerical instability is a failed candidate, not a replaced model or fabricated score.
            done={'state':'REJECTED_UNSTABLE','trial':trial,'folder':str(folder),'search_spec_sha256':fingerprint,
                  'error':repr(error),'finished_utc':utcnow()}
        atomic_json(folder/'completion.json',done);completed.append(done)
        atomic_json(output/'trial-results.json',completed)
        print(json.dumps(done),flush=True)
    selected={}
    for family in ('persistence','VARX','LDS'):
        candidates=[r for r in completed if r['trial']['family']==family and r['state']=='COMPLETE']
        if not candidates:raise RuntimeError('No finite fitted candidate in required family '+family)
        selected[family]=min(candidates,key=lambda r:(r['selection_neural_crps'],object_hash(r['trial'])))
    result={'state':'COMPLETE','selected':selected,'trials':len(completed),
            'unstable_trials':sum(r['state']!='COMPLETE' for r in completed),
            'search_spec_sha256':fingerprint,'protected_test_opened':False,
            'fidelity_participants_used_for_selection':False,'finished_utc':utcnow()}
    atomic_json(output/'completion.json',result);atomic_json(output/'status.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/retrospective.json')
    parser.add_argument('--pipeline',choices=['conservative','cardiac_robust'],default='conservative')
    parser.add_argument('--task',choices=['forced_simulation','autonomous_forecast'],default='forced_simulation')
    parser.add_argument('--context',type=int,choices=[60,180,600],default=60)
    parser.add_argument('--common-context',type=int,choices=[600])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    for path in (args.output,args.run_root):
        if not path.resolve().is_relative_to(ROOT/'results'):parser.error('Run and output paths must be inside project results/')
    if not 1<=args.workers<=16:parser.error('Use 1 to 16 CPU workers')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'search.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This baseline search is already active')
    try:
        run_search(args.run_root,read_json(args.config),args.output,args.pipeline,args.task,args.context,args.common_context,args.workers)
    except BaseException as error:
        atomic_json(args.output/'status.json',{'state':'FAILED','pid':os.getpid(),'error':repr(error),'updated_utc':utcnow()})
        raise


if __name__=='__main__':main()
