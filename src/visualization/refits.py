"""Check group contrasts and draw aggregate previews without individual records."""
import csv
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[2] / 'data' / 'panels'


def rows(name):
    with (DATA / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def check():
    arms = rows('refit_means.csv')
    grid = {(x['target'], int(x['seed']), x['condition'], x['readout']): float(x['mean_mae'])
            for x in arms if int(x['n']) == 16}
    targets = ['current_eeg', 'history_eeg', 'body_slow']
    seeds = list(range(3101, 3106))
    if len(grid) != 60 or len(arms) != 60:
        raise ValueError('Incomplete arm grid')

    def value(target, arm, seed):
        readout, condition = arm.split('/')
        return grid[target, seed, condition, readout]

    def close(x, y):
        if not math.isclose(x, float(y), rel_tol=0, abs_tol=1e-12):
            raise ValueError((x, y))

    tests = sorted(rows('refit_tests.csv'), key=lambda row: float(row['p']))
    if len(tests) != 4 or len({(r['target'], r['right']) for r in tests}) != 4:
        raise ValueError('Expected the four diagnostic contrasts')
    adjusted = 0.
    for i, r in enumerate(tests):
        differences = [value(r['target'], r['left'], s) - value(r['target'], r['right'], s)
                       for s in seeds]
        close(mean(differences), r['effect'])
        adjusted = max(adjusted, min(1., (4 - i) * float(r['p'])))
        close(adjusted, r['holm_p'])

    curves = rows('forecast_steps.csv')
    observed = {(r['comparator'], int(r['horizon'])) for r in curves}
    expected = {(c, h) for c in ['eeg', 'mask_only', 'matched_shuffle'] for h in range(1, 16)}
    if observed != expected or len(curves) != 45:
        raise ValueError('Incomplete matched forecast series')
    for r in curves:
        if int(r['people']) != 16 or int(r['windows']) != 1437:
            raise ValueError('Wrong cohort')
        close(float(r['real_crps']) - float(r['reference_crps']), r['effect'])
    seed_rows = rows('seed_consistency.csv')
    if len(seed_rows) != 15:
        raise ValueError('Incomplete seed table')
    for r in seed_rows:
        t, seed = r['target'], int(r['seed'])
        close(value(t, 'fixed/directed', seed) - value(t, 'refit/directed', seed), r['recovery'])
    profiles = rows('information_profile.csv')
    reference = {r['target']: float(r['mean_mae']) for r in profiles if r['arm'] == 'eeg'}
    if len(profiles) != 16 or len(reference) != 4:
        raise ValueError('Incomplete profile table')
    for r in profiles:
        close(float(r['mean_mae']) - reference[r['target']], r['delta'])
    print('15 seed effects and 16 absolute profile contrasts checked.')
    print('45 horizon contrasts and four refit effects recomputed. Holm uses four stored P values.')
    return targets, seeds, value


def render(folder):
    import matplotlib.pyplot as plt
    targets, seeds, value = check()
    plt.rcParams.update({'svg.hashsalt': 'refit', 'svg.fonttype': 'none', 'font.size': 11})
    for number in [4, 5]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
        for i, ax in enumerate(axes):
            ax.spines[['top', 'right']].set_visible(False)
            if number == 4:
                target = targets[i]
                for arm, color in [('directed', '#086880'), ('random', '#be5933')]:
                    vals = [mean(value(target, r + '/' + arm, s) for s in seeds)
                            for r in ['fixed', 'refit']]
                    ax.plot([0, 1], vals, 'o-', color=color, label=arm.capitalize())
                ax.set(xticks=[0, 1], xticklabels=['Fixed', 'Refit'], ylabel='Mean standardised MAE',
                       title=['A   Current EEG', 'B   Historical EEG'][i])
            else:
                ax.axhline(0, color='#89969b', ls='--', lw=1)
                for t, color in zip(targets, ['#086880', '#be5933', '#7061a6']):
                    vals = [value(t, 'fixed/directed', s) - value(t, 'refit/directed', s) for s in seeds]
                    if not i:
                        vals = [value(t, 'fixed/random', s) - value(t, 'refit/random', s) for s in seeds]
                    ax.plot(seeds, vals, 'o-', color=color, label=t.replace('_', ' '))
                ax.set(xticks=seeds, xticklabels=list(map(str, seeds)), xlabel='Training seed',
                       ylabel='MAE reduction after refitting', title=['Random perturbation', 'Directed perturbation'][i])
            ax.legend(frameon=False, fontsize=9)
        fig.suptitle('Figure %d · Group means only (16 participants)' % number)
        fig.savefig(folder / ('refit%d.svg' % number), metadata={'Date': None})
        plt.close(fig)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        check()
    else:
        path = Path(sys.argv[1])
        path.mkdir(exist_ok=True, parents=True)
        render(path)
