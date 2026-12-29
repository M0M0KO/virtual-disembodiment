"""Immutable raw archives -> causal per-record features and train-only scaling."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .real_signals import (BODY_FEATURES, EEG_FEATURES, cardiac_regression_sufficient_stats,
                           causal_grid, waveform_to_features)
from .retrospective_protocol import DOSE_ECG, DOSE_EEG, LABEL_COLUMNS
from .run_io import atomic_json, atomic_npz, file_hash, object_hash, read_json, utcnow


OPTIONAL = {'Intellivue/PLETH':'pleth', 'Intellivue/RESP':'resp_derived',
            'Intellivue/NIBP_SYS':'systolic_pressure', 'Intellivue/NIBP_DIA':'diastolic_pressure',
            'Intellivue/NIBP_MEAN':'mean_pressure'}
ALLOWED_COLUMNS = frozenset(('Time', *DOSE_EEG, DOSE_ECG, *OPTIONAL, 'Propofol', 'Midazolam'))


class SourceClockReview(ValueError):
    """Prespecified clock eligibility failure, not a numerical/model failure."""


def load_dose_record(project, record, config):
    """Do not even load SOC/MOAAS/EVENT/Endoscopy columns into the frame."""
    if LABEL_COLUMNS & ALLOWED_COLUMNS:
        raise AssertionError('Clinical labels entered the acquisition allowlist')
    with zipfile.ZipFile(Path(project)/'data/raw/dose_i/18483292/data.zip') as z:
        with z.open(record['archive_member']) as f:
            frame = pd.read_csv(f, usecols=lambda name: name in ALLOWED_COLUMNS,
                                dtype={k:np.float64 for k in ALLOWED_COLUMNS if k!='Time'})
    if not set(('Time',*DOSE_EEG,DOSE_ECG)).issubset(frame):
        raise ValueError('Missing required synchronized raw channels')
    source_rows=len(frame)
    dates = pd.to_datetime(frame['Time'], format='%Y-%m-%d %H:%M:%S.%f', errors='raise')
    raw_ns = dates.astype('int64').to_numpy()
    if np.any(np.diff(raw_ns)<0):
        raise SourceClockReview('Source clock moves backwards; never sort to conceal it: '+record['recording_id'])
    duplicates=frame['Time'].duplicated(keep=False)
    if duplicates.any():
        for _,group in frame[duplicates].groupby('Time',sort=False):
            if (group.nunique(dropna=False)>1).any():
                raise SourceClockReview('Conflicting observations at a duplicate timestamp require source review: '+record['recording_id'])
            if any(name in group and group[name].notna().any() for name in ('Propofol','Midazolam')):
                raise SourceClockReview('Duplicate drug annotations cannot be collapsed automatically: '+record['recording_id'])
        frame=frame.loc[~frame['Time'].duplicated(keep='first')].copy()
        dates=pd.to_datetime(frame['Time'],format='%Y-%m-%d %H:%M:%S.%f',errors='raise')
        raw_ns=dates.astype('int64').to_numpy()
    frame=frame.drop(columns='Time')
    delta=np.diff(raw_ns)
    if np.any(delta<=0) or np.any(delta%4_000_000):
        raise SourceClockReview('Source clock is not aligned with its published 4-ms grid: '+record['recording_id'])
    times = (raw_ns-raw_ns[0])/1e9
    end = times[-1]+0.004
    proc = config['preprocessing']
    eeg, masks = [], []
    for name in DOSE_EEG:
        _,v,m = causal_grid(times,frame[name].to_numpy(),proc['eeg_grid_hz'],end,proc['eeg_max_hold_sec'])
        eeg.append(v); masks.append(m)
    _,ecg,ecg_mask = causal_grid(times,frame[DOSE_ECG].to_numpy(),proc['ecg_grid_hz'],end,
                                proc['ecg_max_hold_sec'])
    extra = {name:(times,frame[column].to_numpy()) for column,name in OPTIONAL.items() if column in frame}
    nsec = min(len(eeg[0])//proc['eeg_grid_hz'],len(ecg)//proc['ecg_grid_hz'])
    forcing = np.zeros((nsec,2),dtype=np.float32)
    index = np.floor(times).astype(int)
    for col, name in enumerate(('Propofol','Midazolam')):
        if name in frame:
            v = frame[name].to_numpy(); good = np.isfinite(v)&(index<nsec)
            if np.any(v[good]<0):
                raise ValueError('Negative administration annotation requires source review')
            forcing[:,col] = np.bincount(index[good],weights=v[good],minlength=nsec)[:nsec]
    return {'eeg':np.column_stack(eeg), 'eeg_valid':np.column_stack(masks),
            'ecg':ecg, 'ecg_valid':ecg_mask, 'extra':extra, 'forcing_mg':forcing,
            'source_start_ns':int(raw_ns[0]), 'duration_sec':end, 'source_rows':source_rows,
            'identical_non_drug_duplicates_collapsed':source_rows-len(frame),
            'clock_gap_count':int(np.sum(delta>4_000_000))}


def source_artifacts(project, record, nsec, source_start_ns):
    archive = Path(project)/'data/raw/dose_i/18483292/artifacts.zip'
    wanted = record['recording_id']+'_artifacts.csv'
    mask = np.zeros(nsec,dtype=bool)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if Path(n).name==wanted]
        if len(names)!=1:
            raise ValueError('Expected exactly one source artifact annotation file: '+wanted)
        frame = pd.read_csv(io.BytesIO(z.read(names[0])))
    begin = (pd.to_datetime(frame['begin_idx']).astype('int64').to_numpy()-source_start_ns)/1e9
    end = (pd.to_datetime(frame['end_idx']).astype('int64').to_numpy()-source_start_ns)/1e9
    marked = frame['is_artifact'].astype(str).str.lower().map({'true':True,'false':False})
    if marked.isna().any():
        raise ValueError('Unrecognized source artifact boolean')
    for a,b,bad in zip(begin,end,marked):
        if bad:
            lo=max(0,int(np.floor(a))); hi=min(nsec,int(np.ceil(b)))
            mask[lo:hi] = True
    return mask


def fit_cardiac_coefficients(project, manifest, config, output):
    """Physical-waveform nuisance regression fitted on DEVELOPMENT subjects."""
    output=Path(output)
    config_hash=object_hash(config['preprocessing'])
    source_hash=object_hash(manifest['source_checks'])
    path=output/'cardiac-regression.json'
    if path.exists():
        result=read_json(path)
        if result['preprocessing_sha256']!=config_hash or result['source_checks_sha256']!=source_hash:
            raise ValueError('Cardiac calibration snapshot differs')
        return np.asarray(result['beta_uv_per_mv'])
    xx=np.zeros((3,3)); xy=np.zeros((3,2)); samples=0; contributors=[];exclusions=[]
    for record in manifest['records']:
        if record['split']!='development':
            continue
        try:
            raw=load_dose_record(project,record,config)
        except SourceClockReview as error:
            exclusions.append({'recording_id':record['recording_id'],'reason':str(error)})
            continue
        good=raw['eeg_valid'] & (np.abs(raw['eeg'])<config['preprocessing']['eeg_saturation_uv'])
        sxx,sxy,n=cardiac_regression_sufficient_stats(raw['eeg'],good,raw['ecg'],raw['ecg_valid'],config['preprocessing'])
        xx+=sxx; xy+=sxy; samples+=n; contributors.append(record['participant_id'])
        atomic_json(output/'status.json',{'state':'CARDIAC_CALIBRATION_DEVELOPMENT_ONLY',
                    'pid':os.getpid(),'updated_utc':utcnow(),'completed':len(contributors),
                    'total':manifest['split_counts']['development'],'protected_participants_read':False})
    ridge=max(np.trace(xx)/len(xx),1e-12)*1e-6
    beta=np.linalg.solve(xx+ridge*np.eye(3),xy)
    atomic_json(path,{'beta_uv_per_mv':beta.tolist(),'contributors':contributors,
                     'samples':samples,'ridge':ridge,'preprocessing_sha256':config_hash,'source_clock_exclusions':exclusions,
                     'source_checks_sha256':source_hash,'fit_partition':'development',
                     'lags_sec':config['preprocessing']['artifact_regression_lags_sec'],
                     'fitted_utc':utcnow(),'source_eeg_unit':'uV','source_ecg_unit':'mV',
                     'interpretation':'linear cardiac-field sensitivity pipeline, not proof that all neural heartbeat activity is removed'})
    return beta


def process_dose_record(task):
    project,record,config,output,beta,input_hash,code_hash=task
    output=Path(output)
    data_path=output/(record['recording_id']+'.npz'); receipt=output/(record['recording_id']+'.json')
    if receipt.exists():
        r=read_json(receipt)
        if r['input_sha256']!=input_hash or r['code_sha256']!=code_hash:
            raise ValueError('Existing feature receipt has different inputs or code; choose a new run')
        if r.get('state')=='EXCLUDED_SOURCE_CLOCK':return r
        if not data_path.is_file() or file_hash(data_path)!=r['output_sha256']:
            raise ValueError('Existing feature checkpoint is missing or corrupt')
        return r
    try:
        raw=load_dose_record(project,record,config)
    except SourceClockReview as error:
        r={'state':'EXCLUDED_SOURCE_CLOCK','participant_id':record['participant_id'],
           'recording_id':record['recording_id'],'split':record['split'],'dataset':'DOSE-I',
           'input_sha256':input_hash,'code_sha256':code_hash,'source_member':record['archive_member'],
           'reason':str(error),'eligibility_basis':'recoverable alignment, no unresolved clock discontinuity',
           'original_archive_retained':True,'clinical_labels_loaded':False,'processed_utc':utcnow()}
        atomic_json(receipt,r)
        return r
    features,qrs=waveform_to_features(raw['eeg'],raw['eeg_valid'],raw['ecg'],raw['ecg_valid'],
                                     config['preprocessing'],raw['extra'],np.asarray(beta))
    nsec=len(features['token_end_sec'])
    artifact=source_artifacts(project,record,nsec,raw['source_start_ns'])
    # Source QC can be retrospective, so it does NOT enter history feature masks.
    for pipeline in config['preprocessing']['pipelines']:
        features['target_mask_'+pipeline]=features['neural_mask_'+pipeline] & (~artifact[:,None])
    features.update(forcing_mg=raw['forcing_mg'],source_artifact_mask=artifact,
                    elapsed_sec=np.arange(nsec,dtype=np.float32),
                    raw_eeg_uv=raw['eeg'].astype(np.float32),raw_eeg_available=raw['eeg_valid'],
                    raw_ecg_mv=raw['ecg'].astype(np.float32),raw_ecg_available=raw['ecg_valid'])
    atomic_npz(data_path,**features)
    r={'state':'ELIGIBLE_FEATURES','participant_id':record['participant_id'],'recording_id':record['recording_id'],
       'split':record['split'],'dataset':'DOSE-I','tokens':nsec,
       'input_sha256':input_hash,'code_sha256':code_hash,'output_sha256':file_hash(data_path),
       'feature_file':str(data_path),'source_member':record['archive_member'],
       'source_rows':raw['source_rows'],'source_duration_sec':raw['duration_sec'],
       'identical_non_drug_duplicates_collapsed':raw['identical_non_drug_duplicates_collapsed'],
       'clock_gap_count':raw['clock_gap_count'],
       'source_start_ns':raw['source_start_ns'],
       'neural_features':[f'EEG{c+1}/{f}' for c in range(2) for f in EEG_FEATURES],
       'peripheral_features':list(BODY_FEATURES),'r_peak_quality':qrs,
       'source_artifact_fraction':float(artifact.mean()),
       'history_source_artifact_mask_used':False,'clinical_labels_loaded':False,
       'processed_utc':utcnow()}
    atomic_json(receipt,r)
    return r


def fit_feature_scaling(records, output):
    """Equal participant-weighted first/second moments, no held-out values."""
    rows=[r for r in records if r['split']=='development' and r.get('state')!='EXCLUDED_SOURCE_CLOCK']
    if not rows:
        raise ValueError('No development feature records')
    names=('neural_conservative','neural_cardiac_robust','body')
    stats={name:[] for name in names}
    for r in rows:
        with np.load(r['feature_file'],allow_pickle=False) as f:
            for name in names:
                x=np.asarray(f[name],dtype=float)
                count=np.isfinite(x).sum(axis=0)
                mean=np.divide(np.nansum(x,axis=0),count,out=np.full(x.shape[1],np.nan),where=count>0)
                square=np.divide(np.nansum(x*x,axis=0),count,out=np.full(x.shape[1],np.nan),where=count>0)
                stats[name].append((mean,square))
    result={'fit_partition':'development','contributors':[r['participant_id'] for r in rows],
            'participant_weighted':True,'created_utc':utcnow()}
    for name, values in stats.items():
        means=np.asarray([v[0] for v in values]); squares=np.asarray([v[1] for v in values])
        count=np.isfinite(means).sum(axis=0)
        active=count>0
        mean=np.divide(np.nansum(means,axis=0),count,out=np.zeros(means.shape[1]),where=active)
        second=np.divide(np.nansum(squares,axis=0),count,out=np.ones(means.shape[1]),where=active)
        scale=np.sqrt(np.maximum(second-mean**2,1e-8))
        result[name]={'mean':mean.tolist(),'scale':scale.tolist(),'active':active.tolist(),
                      'participants_with_data':count.tolist()}
    atomic_json(Path(output)/'feature-scaling.json',result)
    return result


def prepare_dose(project, manifest, config, output, code_hash):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    cardiac=fit_cardiac_coefficients(project,manifest,config,output)
    input_hash=object_hash({'source':manifest['source_checks'],'preprocessing':config['preprocessing'],
                            'cardiac_beta':cardiac.tolist(),'split_seed':manifest['split_seed']})
    done=output/'feature-manifest.json'
    if done.exists():
        prior=read_json(done)
        if prior['input_sha256']!=input_hash or prior['code_sha256']!=code_hash:
            raise ValueError('Completed preprocessing uses different code/inputs; retain it under its original run')
        for r in prior['records']:
            if r.get('state')=='EXCLUDED_SOURCE_CLOCK':continue
            if file_hash(r['feature_file'])!=r['output_sha256']:
                raise ValueError('Completed feature checkpoint no longer matches its checksum')
        return prior
    records=[]
    with ProcessPoolExecutor(max_workers=config['preprocessing']['workers']) as pool:
        tasks=[(str(project),r,config,str(output/'records'),cardiac.tolist(),input_hash,code_hash)
               for r in manifest['records']]
        futures={pool.submit(process_dose_record,t):t[1]['recording_id'] for t in tasks}
        for future in as_completed(futures):
            r=future.result();records.append(r)
            atomic_json(output/'status.json',{'state':'DOSE_FEATURES','pid':os.getpid(),'updated_utc':utcnow(),
                        'completed':len(records),'total':len(tasks),'last_recording':r['recording_id']})
            print(json.dumps({'stage':'DOSE_FEATURES','completed':len(records),'total':len(tasks)}),flush=True)
    records.sort(key=lambda r:r['recording_id'])
    fit_feature_scaling(records,output)
    exclusions=[r for r in records if r.get('state')=='EXCLUDED_SOURCE_CLOCK']
    summary={'state':'COMPLETE','records':records,'input_sha256':input_hash,'code_sha256':code_hash,
             'source_records':len(records),'eligible_feature_records':len(records)-len(exclusions),
             'source_clock_exclusions':exclusions,
             'finished_utc':utcnow(),'clinical_labels_loaded':False,
             'pipelines':config['preprocessing']['pipelines']}
    atomic_json(output/'feature-manifest.json',summary)
    atomic_json(output/'status.json',{'state':'COMPLETE','completed':len(records),'total':len(records),
                                    'updated_utc':utcnow(),'training_started':False})
    return summary
