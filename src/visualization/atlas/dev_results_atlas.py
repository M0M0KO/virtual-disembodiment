"""Virtual frozen-result atlas. Descriptive analysis and figures; no model execution.

Independent units are participants. Existing seed summaries are verified before use.
The three additional association tests form one explicitly exploratory family.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
from scipy.stats import rankdata

TARGETS = ['current_eeg', 'history_eeg', 'body_slow']
NAMES = {'current_eeg': 'Current EEG', 'history_eeg': 'Past EEG', 'body_slow': 'Slow bodily signals',
         'dosing_history': 'Dosing history'}
ARMS = ['eeg', 'eeg_all_body', 'matched_shuffle', 'mask_only']
ARM_NAMES = {'eeg': 'EEG only', 'eeg_all_body': 'Real body',
             'matched_shuffle': 'Shuffled body', 'mask_only': 'Mask only'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def unique(frame, columns):
    if frame.duplicated(columns).any():
        raise ValueError('Duplicate units: ' + ','.join(columns))


def mean_ci(values, rng, draws=10000):
    v = np.asarray(values, float)
    if len(v) < 2 or not np.isfinite(v).all():
        raise ValueError('Invalid participant values')
    boot = v[rng.integers(0, len(v), (draws, len(v)))].mean(axis=1)
    return float(v.mean()), *map(float, np.quantile(boot, [.025, .975]))


def holm(values):
    a = np.asarray(values, float)
    order = np.argsort(a)
    adjusted = np.minimum(1., np.maximum.accumulate((len(a) - np.arange(len(a))) * a[order]))
    out = np.empty_like(a)
    out[order] = adjusted
    return out


def row_rho(x, y):
    x = rankdata(x, axis=-1)
    y = rankdata(y, axis=-1)
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((x*x).sum(axis=-1) * (y*y).sum(axis=-1))
    return np.divide((x*y).sum(axis=-1), denom,
                     out=np.full(np.shape(denom), np.nan), where=denom > 0)


def association(frame, ident, xcol, ycol, seed, draws, permutations):
    ok = np.isfinite(frame[xcol]) & np.isfinite(frame[ycol])
    used = frame.loc[ok, ['person', xcol, ycol]].copy()
    x, y = used[xcol].to_numpy(), used[ycol].to_numpy()
    if len(used) < 8:
        raise ValueError('Insufficient participant pairs for ' + ident)
    rng = np.random.default_rng(seed)
    effect = float(row_rho(x, y))
    ix = rng.integers(0, len(x), (draws, len(x)))
    boots = row_rho(x[ix], y[ix])
    finite = boots[np.isfinite(boots)]
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    null = np.array([rng.permutation(ry) for _ in range(permutations)]) @ rx
    null /= np.linalg.norm(rx) * np.linalg.norm(ry)
    p = float((1 + np.count_nonzero(np.abs(null) >= abs(effect) - 1e-12)) / (permutations + 1))
    loo = [float(row_rho(np.delete(x, i), np.delete(y, i))) for i in range(len(x))]
    return dict(association=ident, x=xcol, y=ycol, people=len(x), rho=effect,
                lo=float(np.quantile(finite, .025)), hi=float(np.quantile(finite, .975)),
                permutation_p=p, permutations=permutations, bootstrap_draws=draws,
                constant_bootstrap_draws=int(draws-len(finite)),
                leave_one_min=min(loo), leave_one_max=max(loo),
                excluded_people=';'.join(frame.loc[~ok, 'person'].tolist()))


def prepare_stats(config, output):
    started = time.monotonic()
    cfg = json.loads(Path(config).read_text())
    if cfg['protected_test_opened'] or cfg['primary_subset'] != 'matched':
        raise PermissionError('Analysis scope differs')
    out = Path(output).parent
    tables, sources = out/'tables', out/'source_data'
    tables.mkdir(parents=True, exist_ok=True)
    sources.mkdir(parents=True, exist_ok=True)
    loaded, inventory = {}, []
    for key, meta in cfg['inputs'].items():
        path = Path(meta['path'])
        if sha(path) != meta['sha256']:
            raise ValueError('Input checksum differs: ' + key)
        data = pd.read_csv(path)
        before = len(data)
        if key.startswith('readout_'):
            data = data[data.subset == 'matched'].copy()
            rule = 'Original successful-match subset; all targets and reader conditions retained'
        elif key in ['geometry', 'geometry_people', 'geometry_reliability']:
            data = data[(data.subset == 'matched') & (data.lineage == 'four') & (data.dim == 'full')].copy()
            rule = 'Matched four-arm lineage, existing full-dimensional results; all remaining rows retained'
        elif key == 'probe_people':
            data = data[(data.subset == 'matched') & (data.lineage == 'four') &
                        (data.state == 'brain_encode') & (data.dim == 'full') &
                        (data['mode'] == 'unconditional') &
                        data.target.isin(TARGETS + ['dosing_history'])].copy()
            rule = 'Matched four-arm full brain encoding, unconditional reader; four declared information targets'
        elif key == 'spectrum_people':
            data = data[(data.subset == 'matched') & (data.lineage == 'four') &
                        (data.state == 'brain_encode')].copy()
            rule = 'Matched four-arm brain-encoding spectrum'
        else:
            rule = 'All source rows retained, including existing sensitivity cohorts'
        data.to_csv(sources/(key+'.csv'), index=False)
        loaded[key] = data
        inventory.append(dict(key=key, parent_run=meta['parent_run'], original_path=str(path),
                              original_sha256=meta['sha256'], rows_before=before, rows_exported=len(data),
                              selection_rule=rule, exported_sha256=sha(sources/(key+'.csv'))))
    write_json(out/'source-inventory.json', inventory)
    rng = np.random.default_rng(cfg['analysis_seed'])
    people, seeds, contrasts = [loaded[k] for k in ['readout_people','readout_seeds','readout_contrasts']]
    unique(people, ['person','target','condition','readout'])
    unique(seeds, ['person','target','condition','readout','seed'])
    if set(seeds.seed) != set(cfg['seeds']) or people.person.nunique() != cfg['participant_n']:
        raise ValueError('Participant or seed scope changed')
    recovered = seeds.groupby(['person','target','condition','readout']).loss.mean().sort_index()
    declared = people.set_index(['person','target','condition','readout']).loss.sort_index()
    if not recovered.index.equals(declared.index) or not np.allclose(recovered, declared, atol=1e-12):
        raise ValueError('Within-participant seed aggregation differs')
    summary = []
    for (target, condition, reader), group in people.groupby(['target','condition','readout'], sort=False):
        mean, lo, hi = mean_ci(group.loss, rng, cfg['bootstrap_resamples'])
        summary.append(dict(target=target, condition=condition, readout=reader, people=len(group),
                            mean=mean, lo=lo, hi=hi))
    pd.DataFrame(summary).to_csv(tables/'table01_readout_means.csv', index=False)
    # Reproduce every archived paired effect before presenting it.
    for row in contrasts.itertuples():
        block = people[people.target == row.target]
        wide = block.pivot(index='person', columns=['readout','condition'], values='loss')
        effect = (wide[tuple(row.left.split('/'))] - wide[tuple(row.right.split('/'))]).mean()
        if not np.isclose(effect, row.effect, atol=1e-12):
            raise ValueError('Archived contrast did not reproduce')
    contrasts.to_csv(tables/'table02_archived_readout_contrasts.csv', index=False)
    rows, seed_rows = [], []
    for target in TARGETS:
        block = people[people.target == target]
        wide = block.pivot(index='person', columns=['readout','condition'], values='loss')
        raw = seeds[seeds.target == target].pivot(index=['person','seed'], columns=['readout','condition'], values='loss')
        for person in wide.index:
            fixed = float(wide.loc[person, ('fixed','directed')])
            adapted = float(wide.loc[person, ('refit','directed')])
            seed_delta = raw.loc[person, ('fixed','directed')] - raw.loc[person, ('refit','directed')]
            if fixed <= 0:
                raise ValueError('Relative error reduction needs positive denominator')
            rows.append(dict(person=person, target=target, intact=wide.loc[person,('fixed','intact')],
                             fixed=fixed, adapted=adapted, random_adapted=wide.loc[person,('refit','random')],
                             recovery=fixed-adapted, recovery_percent=100*(fixed-adapted)/fixed,
                             adapted_minus_intact=adapted-wide.loc[person,('fixed','intact')],
                             improved_seeds=int((seed_delta>0).sum()), seeds=len(seed_delta)))
        for seed in cfg['seeds']:
            r = raw.xs(seed, level='seed')
            delta = r[('fixed','directed')] - r[('refit','directed')]
            mean, lo, hi = mean_ci(delta, rng, cfg['bootstrap_resamples'])
            seed_rows.append(dict(seed=seed,target=target,people=len(delta),recovery=mean,lo=lo,hi=hi,
                                  improved_people=int((delta>0).sum())))
    recovery = pd.DataFrame(rows)
    recovery.to_csv(tables/'table03_participant_recovery.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(tables/'table04_seed_consistency.csv', index=False)
    counts = []
    for target, b in recovery.groupby('target', sort=False):
        mean, lo, hi = mean_ci(b.recovery_percent, rng, cfg['bootstrap_resamples'])
        counts.append(dict(target=target,people=len(b),improved=int((b.recovery>0).sum()),
                           unchanged=int((b.recovery==0).sum()),worsened=int((b.recovery<0).sum()),
                           improved_in_all_five=int((b.improved_seeds==5).sum()),
                           mean_percent_reduction=mean,lo=lo,hi=hi))
    pd.DataFrame(counts).to_csv(tables/'table05_recovery_counts.csv', index=False)
    profile = loaded['probe_people']
    unique(profile, ['person','target','arm'])
    profile_rows = []
    for target, block in profile.groupby('target', sort=False):
        wide = block.pivot(index='person', columns='arm', values='mae')
        if wide.isna().any().any() or set(wide) != set(ARMS):
            raise ValueError('Reader profile arm pairing differs')
        for arm in ARMS:
            delta = wide[arm] - wide.eeg
            mean, lo, hi = mean_ci(delta, rng, cfg['bootstrap_resamples'])
            relative = 100*delta/wide.eeg
            rm, rl, rh = mean_ci(relative, rng, cfg['bootstrap_resamples'])
            profile_rows.append(dict(target=target,arm=arm,people=len(wide),mean_mae=wide[arm].mean(),
                                     delta=mean,lo=lo,hi=hi,percent_delta=rm,percent_lo=rl,percent_hi=rh))
    pd.DataFrame(profile_rows).to_csv(tables/'table06_information_profile.csv', index=False)
    spectrum = loaded['spectrum_people']
    unique(spectrum,['person','arm'])
    spec_rows = []
    for arm,b in spectrum.groupby('arm', sort=False):
        mean,lo,hi=mean_ci(b.participation_ratio,rng,cfg['bootstrap_resamples'])
        spec_rows.append(dict(arm=arm,people=len(b),mean=mean,lo=lo,hi=hi))
    pd.DataFrame(spec_rows).to_csv(tables/'table07_effective_dimensions.csv', index=False)
    geometry = loaded['geometry']
    g = geometry[(geometry.left=='eeg_all_body') & (geometry.right=='eeg') &
                 geometry.state.isin(['brain_encode','brain_roll1','brain_roll5','brain_roll15'])]
    g.to_csv(tables/'table08_geometry_timecourse.csv', index=False)
    loaded['horizons'].to_csv(tables/'table09_forecast_timecourse.csv', index=False)
    loaded['forecast_weighted'].to_csv(tables/'table10_weighted_forecasts.csv', index=False)
    mixtures = loaded['mixtures']
    mix_rows=[]
    for arm,b in mixtures[mixtures.scope=='matched'].groupby('arm',sort=False):
        unique(b,['person'])
        mean,lo,hi=mean_ci(b.crps,rng,cfg['bootstrap_resamples'])
        mix_rows.append(dict(arm=arm,people=len(b),mean_crps=mean,lo=lo,hi=hi,
                             mean_original_single_crps=b.pure.mean()))
    pd.DataFrame(mix_rows).to_csv(tables/'table11_prediction_mixtures.csv', index=False)
    forecast = loaded['forecast_people']
    f = forecast[(forecast.cohort=='matched') & (forecast.comparator=='eeg') &
                 (forecast.metric=='weighted_1_5_15')][['participant','delta']].rename(
                     columns={'participant':'person','delta':'forecast_penalty'})
    unique(f,['person'])
    if len(f) != cfg['participant_n'] or set(f.person) != set(recovery.person):
        raise ValueError('Readout and forecast participant identities differ')
    joint = recovery.pivot(index='person',columns='target',values='recovery').rename(
        columns={'current_eeg':'current_eeg_recovery','history_eeg':'history_eeg_recovery',
                 'body_slow':'body_recovery'}).reset_index().merge(f,on='person',validate='one_to_one')
    gp = loaded['geometry_people']
    gp = gp[(gp.state=='brain_encode') & (gp.left=='eeg_all_body') &
            (gp.right=='eeg') & (gp.horizon==1)][['person','cka','rsa']]
    unique(gp,['person'])
    joint = joint.merge(gp,on='person',how='left',validate='one_to_one')
    joint['encoding_dissimilarity'] = 1-joint.cka
    joint.to_csv(tables/'table12_association_participants.csv',index=False)
    associations=[]
    for i,(ident,x) in enumerate(zip(cfg['exploratory_association_family'],
            ['current_eeg_recovery','history_eeg_recovery','encoding_dissimilarity'])):
        associations.append(association(joint,ident,x,'forecast_penalty',cfg['analysis_seed']+100+i,
                                        cfg['bootstrap_resamples'],cfg['permutation_resamples']))
    assoc=pd.DataFrame(associations)
    assoc['holm_p']=holm(assoc.permutation_p)
    assoc.to_csv(tables/'table13_exploratory_associations.csv',index=False)
    core = contrasts[contrasts.diagnostic_family.astype(str).str.lower()=='true']
    if len(core)!=4 or not (core.holm_p<.05).all():
        raise ValueError('Frozen diagnostic family differs from parent')
    summary=dict(scope=cfg['scope'],people=cfg['participant_n'],seeds=cfg['seeds'],
                 recovery_counts=counts,associations=assoc.to_dict('records'),
                 original_readout_contrasts_reproduced=len(contrasts),
                 original_four_diagnostic_comparisons=core.to_dict('records'),
                 geometry_people=int(g.people.min()),source_inventory=inventory,
                 original_o6_preserved=True,protected_test_opened=False,
                 new_predictor_fits=0,new_readout_fits=0,new_forward_passes=0,
                 independent_replication=False,elapsed_seconds=time.monotonic()-started)
    write_json(out/'analysis-summary.json',summary)
    write_json(output,dict(state='COMPLETE',analysis_summary='analysis-summary.json',
                          protected_test_opened=False,new_models=0,new_forward_passes=0,
                          statistics_scope='participant summaries and three exploratory rank associations',
                          artifacts={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))


def render(config, statistics, output, tables_override=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.transforms import ScaledTranslation
    from matplotlib.ticker import MaxNLocator
    from audit_panel_alignment import require_matplotlib_panel_alignment
    started=time.monotonic()
    out=Path(output).parent
    tables=Path(tables_override) if tables_override else Path(statistics).parent/'tables'
    stats_root=tables.parent
    summary=json.loads((stats_root/'analysis-summary.json').read_text())
    if summary['protected_test_opened'] or summary['new_forward_passes']:
        raise PermissionError('Rendering scope differs')
    if statistics:
        proof=json.loads(Path(statistics).read_text())
        if proof['state']!='COMPLETE':raise ValueError('Statistics incomplete')
        for name,digest in proof['artifacts'].items():
            if sha(Path(statistics).parent/name)!=digest:raise ValueError('Statistics artifact differs')
    (out/'figures').mkdir(parents=True,exist_ok=True)
    (out/'qa').mkdir(exist_ok=True)
    (out/'code').mkdir(exist_ok=True)
    for name in ['dev_results_atlas.py','audit_panel_alignment.py','audit_pdf_text.py','audit_figure_collisions.py']:
        src=Path(__file__).with_name(name)
        if src.is_file() and src.resolve()!=(out/'code'/name).resolve():shutil.copy2(src,out/'code'/name)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
        'font.size':7.5,'axes.titlesize':9,'axes.labelsize':7.5,'xtick.labelsize':7,
        'ytick.labelsize':7,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
        'savefig.facecolor':'white','figure.facecolor':'white','lines.linewidth':1.3})
    blue,teal,purple,gray='#356DAB','#168778','#8864A7','#87929F'
    target_colors=dict(zip(TARGETS,[blue,teal,purple]))
    arm_colors={'eeg':gray,'eeg_all_body':blue,'matched_shuffle':'#B09B75','mask_only':'#8A7CA8'}
    read=lambda name:pd.read_csv(tables/name)
    src=lambda name:pd.read_csv(stats_root/'source_data'/(name+'.csv'))
    figure_records=[]
    pdf=PdfPages(out/'Virtual_results_atlas.pdf')

    def label(ax,letter,title):
        ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-12/72,5/72,ax.figure.dpi_scale_trans),
                fontweight='bold',fontsize=10,ha='left',va='baseline')
        ax.set_title(title,loc='left',pad=7)
        ax.grid(axis='y',color='#E8ECF1',linewidth=.5)
        ax.set_axisbelow(True)

    def save(fig,name,title,note,exclude=()):
        fig.suptitle(title,x=.08,y=fig.subplotpars.top+35/(72*fig.get_figheight()),ha='left',fontsize=12,fontweight='bold')
        fig.text(.08,.02,note,fontsize=6.5,ha='left',va='bottom')
        require_matplotlib_panel_alignment(fig,json_out=out/'qa'/(name+'.alignment.json'),
            tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,
            strict=True,exclude_axes=list(exclude))
        base=out/'figures'/name
        fig.savefig(str(base)+'.pdf')
        fig.savefig(str(base)+'.svg')
        fig.savefig(str(base)+'.png',dpi=350)
        fig.savefig(str(base)+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        pdf.savefig(fig)
        figure_records.append(dict(figure=name,title=title,note=note))
        plt.close(fig)

    # Figure 1: paired recovery and the archived corrected diagnostic family.
    people=src('readout_people')
    means=read('table01_readout_means.csv')
    contrasts=read('table02_archived_readout_contrasts.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.1))
    fig.subplots_adjust(left=.12,right=.97,bottom=.14,top=.87,wspace=.50,hspace=.65)
    for ax,target,letter in zip(axs.flat[:3],TARGETS,'abc'):
        b=people[people.target==target].pivot(index='person',columns=['readout','condition'],values='loss')
        cols=[('fixed','intact'),('fixed','directed'),('refit','directed')]
        for _,row in b.iterrows():
            ax.plot(range(3),[row[c] for c in cols],color='#BAC3CD',alpha=.7,lw=.65,zorder=1)
        for i,(mode,cond) in enumerate(cols):
            vals=b[(mode,cond)].to_numpy()
            jitter=np.linspace(-.045,.045,len(vals))
            color=[gray,purple,teal][i]
            ax.scatter(i+jitter,vals,s=9,color=color,alpha=.55,zorder=2,edgecolors='none')
            r=means[(means.target==target)&(means.condition==cond)&(means.readout==mode)].iloc[0]
            ax.errorbar(i,r['mean'],yerr=[[r['mean']-r.lo],[r.hi-r['mean']]],fmt='o',
                        color='#172B42',ms=4,capsize=3,lw=1.3,zorder=4)
        ax.set_xticks(range(3),['Intact','Weakened\nfixed reader','Weakened\nadapted reader'])
        ax.set_xlim(-.35,2.35)
        ax.set_ylabel('Readout error (MAE)')
        label(ax,letter,NAMES[target])
    ax=axs.flat[3]
    core=contrasts[contrasts.diagnostic_family.astype(str).str.lower()=='true'].copy()
    core=core.set_index(['target','right']).loc[
        [('current_eeg','fixed/directed'),('current_eeg','refit/random'),
         ('history_eeg','fixed/directed'),('history_eeg','refit/random')]].reset_index()
    for i,r in core.iterrows():
        ax.errorbar(r.effect,3-i,xerr=[[r.effect-r.lo],[r.hi-r.effect]],fmt='o',
                    color=target_colors[r.target],ms=4,capsize=2)
    ax.axvline(0,color=gray,lw=.8,ls='--')
    ax.set_yticks(range(4),['Past: vs random','Past: vs fixed','Current: vs random','Current: vs fixed'])
    ax.set_ylim(-.5,3.5)
    ax.set_xlabel('Adapted directed reader: MAE difference')
    label(ax,'d','Paired diagnostic contrasts')
    save(fig,'Fig01_readout_recovery','EEG accessibility recovers with readout adaptation',
         'a-c: 16 participants, five seeds averaged; mean and participant-bootstrap 95% CI.\n'
         'd: archived paired 95% CIs; all four frozen EEG contrasts pass Holm correction. Lower MAE is better.')

    # Figure 2: every participant and every technical replicate is retained.
    recovery=read('table03_participant_recovery.csv')
    seedtab=read('table04_seed_consistency.csv')
    ids=sorted(recovery.person.unique())
    matrix=recovery.pivot(index='person',columns='target',values='recovery_percent').loc[ids,TARGETS]
    fig,axs=plt.subplots(1,2,figsize=(7.2,4.8))
    fig.subplots_adjust(left=.12,right=.95,bottom=.19,top=.85,wspace=.80)
    ax=axs[0]
    vmax=max(5.,float(np.max(np.abs(matrix.to_numpy()))))
    im=ax.imshow(matrix.to_numpy(),cmap='PuOr_r',norm=TwoSlopeNorm(vcenter=0,vmin=-vmax,vmax=vmax),aspect='auto')
    ax.grid(False)
    ax.set_yticks(range(len(ids)),['P'+str(i+1).zfill(2) for i in range(len(ids))])
    ax.set_xticks(range(3),['Current\nEEG','Past\nEEG','Slow\nbody'])
    label(ax,'a','Individual adaptation benefit')
    ax.grid(False)
    ax.set_ylabel('Participants (fixed ID order)')
    cax=fig.add_axes([.445,.19,.014,.66])
    cb=fig.colorbar(im,cax=cax)
    cb.set_label('Readout error reduction (%)',fontsize=7,labelpad=5)
    ax=axs[1]
    for j,target in enumerate(TARGETS):
        b=seedtab[seedtab.target==target].sort_values('seed')
        offsets=np.linspace(-.15,.15,len(b))
        for off,r in zip(offsets,b.itertuples()):
            ax.errorbar(r.recovery,j+off,xerr=[[r.recovery-r.lo],[r.hi-r.recovery]],fmt='o',
                        color=target_colors[target],ms=3,capsize=2,alpha=.85)
    ax.axvline(0,color=gray,lw=.8,ls='--')
    ax.set_yticks(range(3),['Current EEG','Past EEG','Slow body'])
    ax.set_ylim(-.5,2.5)
    ax.invert_yaxis()
    ax.set_xlabel('Fixed minus adapted MAE')
    label(ax,'b','Five-seed consistency')
    save(fig,'Fig02_individual_consistency','Readout recovery across people and model seeds',
         'a: all 16 participants; positive percentages indicate lower error after reader adaptation.\n'
         'b: each point is one seed, with a participant-bootstrap 95% CI; seeds are technical replicates.',exclude=[cax])


    # Figure 3: compare represented content, effective dimensions and two geometry measures.
    profile=read('table06_information_profile.csv')
    specs=read('table07_effective_dimensions.csv')
    geometry=read('table08_geometry_timecourse.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.1))
    fig.subplots_adjust(left=.14,right=.96,bottom=.14,top=.87,wspace=.58,hspace=.65)
    ax=axs[0,0]
    tg=TARGETS+['dosing_history']
    arms=['eeg_all_body','matched_shuffle','mask_only']
    mat=profile.pivot(index='target',columns='arm',values='percent_delta').loc[tg,arms]
    lim=max(10,float(np.max(abs(mat.to_numpy()))))
    im=ax.imshow(mat.to_numpy(),aspect='auto',cmap='PuOr',norm=TwoSlopeNorm(0,-lim,lim))
    for y in range(4):
        for x in range(3):
            v=mat.iloc[y,x]
            ax.text(x,y,f'{v:+.0f}%',ha='center',va='center',fontsize=7,
                    color='white' if abs(v)>lim*.58 else '#172B42')
    ax.set_xticks(range(3),['Real\nbody','Shuffled\nbody','Mask\nonly'])
    ax.set_yticks(range(4),['Current EEG','Past EEG','Slow body','Dosing history'])
    label(ax,'a','Accessible content (n=16)')
    ax.grid(False)
    ax=axs[0,1]
    for j,arm in enumerate(ARMS):
        r=specs[specs.arm==arm].iloc[0]
        vals=src('spectrum_people').query('arm == @arm').participation_ratio.to_numpy()
        ax.scatter(vals,j+np.linspace(-.1,.1,len(vals)),s=7,alpha=.4,color=arm_colors[arm],edgecolors='none')
        ax.errorbar(r['mean'],j,xerr=[[r['mean']-r.lo],[r.hi-r['mean']]],fmt='o',
                    color=arm_colors[arm],ms=4,capsize=3)
    ax.set_yticks(range(4),[ARM_NAMES[a] for a in ARMS])
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel('Effective dimension (participation ratio)')
    label(ax,'b',f'Encoding complexity (n={int(specs.people.min())})')
    states=['brain_encode','brain_roll1','brain_roll5','brain_roll15']
    for ax,metric,letter,title in [(axs[1,0],'cka','c','Linear CKA'),(axs[1,1],'rsa','d','Representational similarity')]:
        b=geometry[geometry.metric==metric].set_index('state').loc[states]
        ax.errorbar(range(4),b.effect,yerr=[b.effect-b.lo,b.hi-b.effect],fmt='o-',
                    color=blue if metric=='cka' else teal,capsize=3,ms=4)
        ax.set_xticks(range(4),['Encode','+1 s','+5 s','+15 s'])
        ax.set_ylim(0,1.03)
        ax.set_ylabel('Real-body vs EEG-only similarity')
        label(ax,letter,title+f' (n={int(b.people.min())})')
    save(fig,'Fig03_information_organization','Bodily inputs reshape accessible content and geometry',
         'a: mean participant-relative MAE change; negative values mean lower error. Descriptive target profile.\n'
         'b-d: means with participant 95% CIs; geometry uses its original window-eligibility rule (see source tables).')

    # Figure 4: preserve the entire archived 1-15-second curve, including sensitivity cohort.
    horizon=read('table09_forecast_timecourse.csv')
    fig,axs=plt.subplots(2,3,figsize=(7.2,5.5))
    fig.subplots_adjust(left=.11,right=.97,bottom=.17,top=.85,wspace=.42,hspace=.64)
    colors=[blue,'#AA8555',purple]
    ymin=float(min(0,horizon.lo.min()))-.001
    ymax=float(max(0,horizon.hi.max()))+.001
    for row,cohort in enumerate(['matched','all']):
        for col,(comp,color) in enumerate(zip(['eeg','matched_shuffle','mask_only'],colors)):
            ax=axs[row,col]
            b=horizon[(horizon.cohort==cohort)&(horizon.comparator==comp)].sort_values('horizon')
            ax.fill_between(b.horizon,b.lo,b.hi,color=color,alpha=.17,lw=0)
            ax.plot(b.horizon,b.effect,'o-',color=color,ms=2.5)
            ax.axhline(0,color=gray,lw=.8,ls='--')
            ax.set_xticks([1,5,10,15])
            ax.set_xlim(.5,15.5)
            ax.set_ylim(ymin,ymax)
            ax.set_xlabel('Forecast horizon (seconds)')
            if col==0:ax.set_ylabel('Real-body minus reference CRPS')
            label(ax,'abcdef'[row*3+col],('Matched' if row==0 else 'All-common')+' vs '+
                  {'eeg':'EEG','matched_shuffle':'shuffle','mask_only':'mask'}[comp])
    save(fig,'Fig04_forecast_horizons','Forecast effects extend across multiple time horizons',
         'Upper row: matched 16 participants / 1,437 windows. Lower row: sensitivity, 20 participants / 2,429 windows.\n'
         'Original pointwise participant-bootstrap 95% CIs; positive values mean higher real-body forecast error.')

    # Figure 5: the entire new three-test exploratory association family.
    assoc=read('table13_exploratory_associations.csv')
    joint=read('table12_association_participants.csv')
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.5))
    fig.subplots_adjust(left=.11,right=.97,bottom=.37,top=.82,wspace=.48)
    titles=['Current EEG recovery','Past EEG recovery','Encoding dissimilarity']
    shared_ymin=min(0.,float(joint.forecast_penalty.min()))-.003
    shared_ymax=max(0.,float(joint.forecast_penalty.max()))+.003
    for i,(ax,r,title) in enumerate(zip(axs,assoc.itertuples(),titles)):
        b=joint[['person',r.x,r.y]].replace([np.inf,-np.inf],np.nan).dropna()
        ax.scatter(b[r.x],b[r.y],s=20,color=[blue,teal,purple][i],alpha=.8,edgecolors='white',linewidths=.4)
        ax.axhline(0,color=gray,lw=.65,ls='--')
        ax.set_ylim(shared_ymin,shared_ymax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_xlabel('Fixed minus adapted MAE' if i<2 else '1 - encoding CKA')
        if i==0:ax.set_ylabel('Real-body minus EEG CRPS\n(original weighted endpoint)')
        label(ax,'abc'[i],title)
        ax.text(0,-.56,f'rho={r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]\nHolm P={r.holm_p:.3f}; n={r.people}',
                transform=ax.transAxes,ha='left',va='bottom',fontsize=6.5)
    save(fig,'Fig05_exploratory_associations','Relating accessible information to forecast differences',
         'One point per participant; all three planned post-hoc associations are shown.\n'
         'Spearman rho with participant-bootstrap 95% CI; 49,999 label permutations; Holm correction across three tests.')
    pdf.close()
    write_json(out/'figure-index.json',figure_records)
    legends=[]
    for i,r in enumerate(figure_records,1):
        legends += [f'Figure {i}. {r["title"]}.',r['note'].replace('\n',' '),'']
    legends += ['Statistics and interpretation',
        'Participants are the independent units. Five model seeds are averaged within participants before primary comparisons.',
        'Archived readout contrasts retain their original four-test Holm correction. New group-mean and relative-error intervals are descriptive participant bootstraps.',
        'The three new association tests were specified for this post-hoc analysis after the parent results were known. Their correction family is separate from the four original readout contrasts.',
        'Geometry-dependent pairs use complete finite values under the original geometry eligibility rule; every missing participant is listed in table13. No participant is removed based on the direction or size of an effect.',
        'Full-dimensional results are used consistently. Lower-dimensional curves remain in the parent atlas and are not searched for a preferred result.',
        'The original forecasting gate and protected-test boundaries remain unchanged. Current/past EEG MAE, bodily-feature MAE and forecast CRPS are different outcomes.']
    (out/'FIGURE_LEGENDS.md').write_text('\n\n'.join(legends),encoding='utf-8')
    # A compact summary table and a complete, readable statistical record.
    report=['# Virtual results atlas','',
        'Five figure pages and participant-level tables from existing development outputs. No new model training, readout training, forward pass or physiological experiment.',
        '', '## Readout adaptation',
        '| Target | Participants with lower error | Lower error in all five seeds | Mean relative error reduction |',
        '| --- | ---: | ---: | ---: |']
    for r in summary['recovery_counts']:
        report.append(f'| {NAMES[r["target"]]} | {r["improved"]}/{r["people"]} | {r["improved_in_all_five"]}/{r["people"]} | {r["mean_percent_reduction"]:.2f}% [{r["lo"]:.2f}, {r["hi"]:.2f}] |')
    report += ['', 'Relative reduction compares the adapted and fixed readers under the same directed intervention. It is a readout measure, not an improvement in future prediction.',
        '', '## Exploratory participant associations',
        '| Comparison with weighted forecast penalty | n | Spearman rho [95% CI] | Holm P |',
        '| --- | ---: | --- | ---: |']
    for r in assoc.itertuples():
        report.append(f'| {r.association} | {r.people} | {r.rho:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.holm_p:.4f} |')
    report += ['', 'The complete three-test family is retained, including intervals crossing zero and large adjusted P values. Correlations describe participant associations in the original development cohort.',
        '', '## Reproduction',
        'The code directory contains the reusable Python source and figure QA helpers. The private source tables remain in the input directory.',
        'To redraw into a new directory: python code/dev_results_atlas.py render --tables /path/to/input/tables --output /path/to/new-folder/completion.json',
        'Software: NumPy, pandas, SciPy, Matplotlib and PyMuPDF; no GPU is required.',
        'Keep this development output in a controlled workspace.']
    (out/'README.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    # The exact exported PDFs are audited. No plotting backend substitution.
    qa_runtime=os.environ.get('VIRTUAL_FIGURE_QA_PATH')
    if qa_runtime:sys.path.insert(0,qa_runtime)
    qa=[]
    for path in sorted((out/'figures').glob('*.pdf')):
        base=out/'qa'/path.stem
        text_cmd=[sys.executable,'-B',str(Path(__file__).with_name('audit_pdf_text.py')),str(path),'--min-pt','5','--json']
        collide_cmd=[sys.executable,'-B',str(Path(__file__).with_name('audit_figure_collisions.py')),str(path),
                     '--json-out',str(base)+'.collision.json','--overlay-pdf',str(base)+'.collision-overlay.pdf']
        env=dict(os.environ)
        if qa_runtime:env['PYTHONPATH']=qa_runtime+os.pathsep+env.get('PYTHONPATH','')
        a=subprocess.run(text_cmd,text=True,capture_output=True,env=env)
        (Path(str(base)+'.text-audit.json')).write_text(a.stdout,encoding='utf-8')
        if a.returncode:raise RuntimeError('PDF glyph audit failed: '+path.name+' '+a.stdout+a.stderr)
        b=subprocess.run(collide_cmd,text=True,capture_output=True,env=env)
        (Path(str(base)+'.collision-log.txt')).write_text(b.stdout+b.stderr,encoding='utf-8')
        qa.append(dict(figure=path.stem,glyph_exit=a.returncode,collision_exit=b.returncode))
    write_json(out/'qa'/'audit-status.json',qa)
    # Preserve failed renders and all exported evidence for diagnosis, then stop.
    if any(r['collision_exit'] for r in qa):
        raise RuntimeError('Rendered collision audit requires repair; inspect qa/audit-status.json')
    write_json(output,dict(state='COMPLETE',protected_test_opened=False,new_model_fits=0,
                           new_readout_fits=0,new_forward_passes=0,figures=len(figure_records),
                           elapsed_seconds=time.monotonic()-started,
                           artifacts={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['development-atlas-statistics','development-atlas-figures','render'])
    p.add_argument('--parents',type=Path)
    p.add_argument('--statistics',type=Path)
    p.add_argument('--tables',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        p.error('Choose a fresh, private output directory outside the checkout')
    if a.output.parent.exists():
        p.error('The output parent must be a new directory')
    if a.action=='development-atlas-statistics':
        if a.parents is None:p.error('--parents required')
        prepare_stats(a.parents,a.output)
    else:
        if a.statistics is None and a.tables is None:p.error('--statistics or --tables required')
        render(a.parents,a.statistics,a.output,a.tables)


if __name__=='__main__':main()
