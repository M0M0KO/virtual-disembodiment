"""Re-estimate matched participant intervals from authorised tables, preserving input order."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

PANELS = Path(__file__).resolve().parents[1] / 'data' / 'panels'


def compare(root):
    rng = np.random.default_rng(20261126)

    def interval(series):
        values = np.asarray(series, float)
        if len(values) != 16 or not np.isfinite(values).all():
            raise ValueError('Expected 16 finite matched observations')
        means = values[rng.integers(0, 16, size=(10000, 16))].mean(axis=1)
        return [values.mean(), *np.quantile(means, [.025, .975])]

    def check(file, calculated, keys):
        expected = pd.read_csv(PANELS / file).set_index(keys).sort_index()
        actual = pd.DataFrame(calculated, columns=keys + list(expected.columns)).set_index(keys).sort_index()
        if not actual.index.is_unique or not actual.index.equals(expected.index):
            raise ValueError('Group keys do not match')
        np.testing.assert_allclose(actual.values, expected.values, rtol=0, atol=1e-12)
        print(file, len(actual), 'rows verified')

    seeds = pd.read_csv(root / 'readout_seeds.csv')
    people = pd.read_csv(root / 'readout_people.csv')
    probes = pd.read_csv(root / 'probe_people.csv')
    keys = ['person', 'target', 'condition', 'readout']
    for table, cols in [(seeds, keys+['seed']), (people, keys), (probes, ['person','target','arm'])]:
        if table.duplicated(cols).any() or set(table['subset']) != {'matched'} or table.person.nunique()!=16:
            raise ValueError('Unexpected sample or duplicate records')
    if set(seeds.seed) != set(range(3101, 3106)) or not seeds.groupby(keys).size().eq(5).all():
        raise ValueError('Expected five paired training seeds')
    pd.testing.assert_series_equal(seeds.groupby(keys).loss.mean().sort_index(),
                                   people.set_index(keys).loss.sort_index(), atol=1e-12, rtol=0)
    arms = []
    for key, group in people.groupby(keys[1:], sort=False):
        arms.append([*key, len(group), *interval(group.loss)])
    check('readout_arms.csv', arms, keys[1:])
    effects, totals, ratios = [], [], []
    for target in ['current_eeg', 'history_eeg', 'body_slow']:
        wide = seeds[seeds.target == target].pivot(index=['person','seed'], columns=['readout','condition'], values='loss')
        fixed = wide['fixed','directed']
        delta = fixed - wide['refit','directed']
        for seed in range(3101, 3106):
            row = delta.xs(seed, level='seed')
            effects.append([seed,target,len(row),*interval(row),sum(row>0)])
        diff = delta.groupby(level='person').mean()
        totals.append([target,16,sum(diff>0),sum(diff==0),sum(diff<0),sum((delta>0).groupby(level='person').all())])
        ratios.append(100*diff/fixed.groupby(level='person').mean())
    check('seed_consistency.csv', effects, ['seed','target'])
    check('recovery_counts.csv', [a+interval(r) for a,r in zip(totals,ratios)], ['target'])
    profiles = []
    for target, group in probes.groupby('target', sort=False):
        wide = group.pivot(index='person', columns='arm', values='mae')
        for arm in ['eeg','eeg_all_body','matched_shuffle','mask_only']:
            delta = wide[arm]-wide.eeg
            profiles.append([target,arm,16,wide[arm].mean(),*interval(delta),*interval(100*delta/wide.eeg)])
    check('information_profile.csv', profiles, ['target','arm'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    compare(parser.parse_args().directory)
