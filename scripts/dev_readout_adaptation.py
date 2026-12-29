"""Verify and deliver the fixed-vs-refit comparison supported by archived data."""
import argparse
from itertools import product
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from virtual_disembodiment.run_io import atomic_json, file_hash, read_json

SEEDS = tuple(range(3101, 3106))
CONDITIONS = ('intact', 'directed', 'random')
TARGETS = ('current_eeg', 'history_eeg', 'body_slow')
FIT_MISSING = 'missing_condition_calibration_states'
SCOPES = ('matched', 'all')
METRICS = {k + '_fixed_mae': k for k in TARGETS}


def checked(meta):
    path = Path(meta['path'])
    if file_hash(path) != meta['sha256']:
        raise ValueError(f'Frozen input differs: {path}')
    return path


def keys(data):
    return list(zip(data['participant_id'].tolist(), data['recording_id'].tolist(),
                    data['forecast_origin_sec'].tolist()))


def validate_roles(cfg, scope):
    with np.load(checked(cfg['covariates'][scope]), allow_pickle=False) as z:
        windows = keys(z)
    permitted = set(cfg['roles'][scope])
    people = {p for p, _, _ in windows}
    expected = (1876, 18) if scope == 'selection' else (2429, 20)
    if (len(windows), len(people)) != expected or len(set(windows)) != len(windows) or not people <= permitted:
        raise PermissionError(f'Frozen participant or row role differs: {scope}')
    return windows, people


def inspect_assets(cfg, held_keys):
    rows = []
    if {int(x) for x in cfg['seeds']} != set(SEEDS):
        raise ValueError('Not the five frozen parent units')
    for seed, files in sorted(cfg['seeds'].items()):
        cal_path = checked(files['intact_calibration'])
        calibration_receipt = read_json(checked(files['representation_receipt']))
        ranked = [r for r in calibration_receipt['rows']
                  if r['arm'] == 'eeg_all_body' and r['role'] == 'selection']
        if len(ranked) != 1 or ranked[0]['state_sha256'] != files['intact_calibration']['sha256']:
            raise ValueError('Natural calibration lineage differs')
        record = ranked[0]
        if record['checkpoint'] != files['checkpoint_sha256'] or record['windows'] != 1876 or record['people'] != 18:
            raise ValueError('Intact calibration checkpoint or eligibility differs')
        actual = read_json(checked(files['heldout_receipt']))
        if (actual['role'] != 'heldout' or actual['conditions'] != list(CONDITIONS)
            or actual['checkpoints'] != [files['checkpoint_sha256']] or actual['protected_test_opened'] is not False
            or not actual['paired_innovations'] or actual['edited_rollout_calls'] != 0):
            raise ValueError('Wrong frozen intervention identity')
        held_path = checked(files['heldout_states'])
        if actual['payload_sha256'] != files['heldout_states']['sha256']:
            raise ValueError('Heldout state receipt differs')
        with np.load(cal_path, allow_pickle=False) as z:
            if z['brain_encode'].shape != (1876, 256):
                raise ValueError('Natural calibration representation has the wrong shape')
        with np.load(held_path, allow_pickle=False) as z:
            if keys(z) != held_keys or z['encode'].shape != (3, 2429, 256):
                raise ValueError('Paired heldout states do not align')
        history_archive = checked(files['historical_phase_score'])
        with zipfile.ZipFile(history_archive) as z:
            if set(z.namelist()) != {x + '.npy' for x in ('person','rid','clock','attenuate','control','eeg')}:
                raise ValueError('Historic archive differs from reviewed score-only scope')
        for condition in CONDITIONS:
            intact = condition == 'intact'
            rows.append(dict(seed=int(seed),checkpoint_sha256=files['checkpoint_sha256'],condition=condition,
                heldout_state_path=str(held_path),heldout_windows=2429,heldout_people=20,
                calibration_state_path=str(cal_path) if intact else '',
                calibration_windows_available=1876 if intact else 0,calibration_people_available=18 if intact else 0,
                status='available_existing_natural_fit' if intact else FIT_MISSING,
                historical_phase_score=str(history_archive)))
    return pd.DataFrame(rows)


def check_coverage(frame, held_keys, donors_path):
    windows = {}
    with np.load(donors_path, allow_pickle=False) as donors:
        for person, recording, origin in held_keys:
            key = ('all', person)
            windows[key] = windows.get(key, 0) + 1
            if donors[recording][origin] >= 0:
                key = ('matched', person)
                windows[key] = windows.get(key, 0) + 1
    for scope,n,total in [('matched',16,1437),('all',20,2429)]:
        counts={p:count for (s,p),count in windows.items() if s==scope}
        if len(counts)!=n or sum(counts.values())!=total:
            raise ValueError('Frozen success subset identity differs')
        rows=frame[frame.subset==scope]
        expected=set(product(CONDITIONS,TARGETS,counts))
        if len(rows)!=len(expected) or set(zip(rows.condition,rows.target,rows.person))!=expected:
            raise ValueError('Archived participant coverage incomplete')
        if not all(row.windows==counts[row.person] for row in rows.itertuples()):
            raise ValueError('Archived participant window counts differ')


def build_outputs(cfg, held_keys):
    people = pd.read_csv(checked(cfg['phase_people']))
    people = people[people.metric.isin(METRICS)].copy()
    people['target'] = people.pop('metric').map(METRICS)
    check_coverage(people, held_keys, checked(cfg['donors']))
    if not np.isfinite(people['loss']).all():
        raise ValueError('A released fixed-readout participant result is nonfinite')
    seeds = pd.read_csv(checked(cfg['phase_seeds']))
    seeds = seeds[seeds.metric.isin(METRICS)].copy()
    seeds['target'] = seeds.pop('metric').map(METRICS)
    cols = ['subset','condition','target','person']
    combined = seeds.groupby(cols)['loss'].agg(['mean','count'])
    expected = people.set_index(cols)['loss'].sort_index()
    if (not combined.index.equals(expected.index) or not combined['count'].eq(5).all()
        or not np.allclose(combined['mean'], expected, rtol=1e-12, atol=1e-12)
        or seeds.duplicated(cols+['seed']).any() or set(seeds.seed)!=set(SEEDS)):
        raise ValueError('Participant-first seed aggregation was not reproduced')
    contrasts = pd.read_csv(checked(cfg['phase_contrasts']))
    contrasts = contrasts[contrasts.metric.isin(METRICS)].copy()
    contrasts['target'] = contrasts.pop('metric').map(METRICS)
    leave = pd.read_csv(checked(cfg['phase_leave_one']))
    leave = leave[leave.metric.isin(METRICS)].copy()
    leave['target'] = leave.pop('metric').map(METRICS)
    ch = [k + '_minus_' + v for k,v in [('directed','intact'),('random','intact'),('directed','random')]]
    expected = set(product(SCOPES,TARGETS,ch))
    if len(contrasts)!=len(expected) or set(zip(contrasts.subset,contrasts.target,contrasts.contrast))!=expected:
        raise ValueError('Frozen contrast inventory differs')
    table = []
    for (subset,target), block in people.groupby(['subset','target'],sort=False):
        wide = block.pivot(index='person',columns='condition',values='loss')
        cc = contrasts[(contrasts.subset==subset) & (contrasts.target==target)]
        for rec in cc.itertuples():
            left,right=rec.contrast.split('_minus_')
            values=wide[left]-wide[right]
            old=leave[(leave.subset==subset)&(leave.target==target)&(leave.contrast==rec.contrast)].set_index('omitted')
            computed=(values.sum()-values)/(len(values)-1)
            if (len(values)!=rec.people or set(old.index)!=set(values.index)
                or not np.isclose(rec.effect,values.mean(),atol=1e-12,rtol=1e-12)
                or not np.allclose(old.loc[values.index,'effect'],computed,atol=1e-12,rtol=1e-12)):
                raise ValueError('Archived paired effect or leave-one result differs')
            table.append(dict(subset=subset,target=target,contrast=rec.contrast,people=rec.people,
                fixed_left_mae=wide[left].mean(),fixed_right_mae=wide[right].mean(),fixed_difference=rec.effect,
                fixed_ci95_low=rec.lo,fixed_ci95_high=rec.hi,fixed_leave_one_min=old.effect.min(),
                fixed_leave_one_max=old.effect.max(),refit_intact_mae=wide.intact.mean(),
                refit_directed_mae=np.nan,refit_random_mae=np.nan,refit_difference=np.nan,
                refit_ci95_low=np.nan,refit_ci95_high=np.nan,refit_status=FIT_MISSING))
    refit=people.copy()
    refit['readout']='condition_refit'
    refit.loc[refit.condition!='intact','loss']=np.nan
    refit['status']=np.where(refit.condition=='intact','reused_identical_natural_fit',FIT_MISSING)
    fixed=people.assign(readout='fixed_natural',status='reused_archived_score')
    return {
        'paired-readout-table':pd.DataFrame(table),
        'participant-errors':pd.concat([fixed,refit],ignore_index=True),
        'fixed-leave-one-person':leave,
    }


def main(config,output):
    cfg = read_json(config)
    for data in cfg['anchors']:
        checked(data)
    for ref in cfg['old_readout_code']:
        checked(ref)
    if read_json(checked(cfg['o6']))['protected_test_opened'] is not False:
        raise PermissionError('Original test state changed')
    _, fit_people=validate_roles(cfg,'selection')
    held_keys,eval_people=validate_roles(cfg,'heldout')
    if fit_people&eval_people:
        raise PermissionError('No readout can fit on the heldout participants')
    assets = inspect_assets(cfg,held_keys)
    tables = build_outputs(cfg,held_keys)
    tables['state-availability'] = assets
    folder = output.parent
    folder.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(folder/f'{name}.csv',index=False)
    atomic_json(output,dict(state='COMPLETE',protected_test_opened=False,
        scope='Development readout archive verification; refit scientific contrast unavailable',
        matched_people=16,matched_windows=1437,all_people=20,all_windows=2429,seeds=list(SEEDS),
        fixed_targets=list(TARGETS),fixed_conditions=list(CONDITIONS),fixed_status='reused_and_checked',
        refit_status=FIT_MISSING,condition_refit_ready=['intact'],condition_refit_missing=['directed','random'],
        missing_seed_condition_pairs=10,role_of_available_perturbed_states='heldout only',fit_on_heldout=False,
        predictor_forwards=0,predictor_fits=0,new_readout_fits=0,
        artifacts={f'{name}.csv':file_hash(folder/f'{name}.csv') for name in tables}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['development-readout-adaptation-audit'])
    parser.add_argument('--parents',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.parents,args.output)
