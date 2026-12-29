"""Bounded retrospective candidate generation and validation-only selection."""
import itertools

import numpy as np

from .run_io import object_hash


def model_configurations(config,kind,backbone,pipeline='conservative',task='forced_simulation'):
    if kind not in ('coupled','brain_only','shared_driver','memory_replacement'):
        raise ValueError('Unknown dynamics family')
    if backbone not in config['models']['architectures']:raise ValueError('Unknown architecture')
    if backbone=='causal_transformer':dimension,layers=256,(12 if kind=='brain_only' else 8)
    else:dimension,layers=512,(6 if kind=='brain_only' else 4)
    # In a neural-only model there is no peripheral loss. Vary the reconstruction
    # weight instead of counting two mathematically identical objectives as trials.
    weights=([0.,.1,.1],[0.,.3,.1]) if kind=='brain_only' else config['training']['loss_weights']
    for lr,decay,weight in itertools.product(config['training']['learning_rates'],config['training']['weight_decays'],weights):
        yield {'kind':kind,'backbone':backbone,'dimension':dimension,'layers':layers,'scale':'pilot',
               'learning_rate':lr,'weight_decay':decay,'loss_weights':list(weight),'pipeline':pipeline,'task':task,
               'context_sec':config['forecast']['primary_context_sec'],'initialization':'scratch'}


def nonrecursive_configurations(config, kind, prior='scratch'):
    body_target = kind in ('feedforward_multimodal', 'body_only')
    weights = config['training']['loss_weights'] if body_target else ([0., .1, 0.], [0., .3, 0.])
    # Consistency is inapplicable to parallel readouts and is explicitly zero.
    weights = [list(w[:2]) + [0.] for w in weights]
    for lr, wd, weight in itertools.product(config['training']['learning_rates'], config['training']['weight_decays'], weights):
        yield {'kind': kind, 'backbone': 'nonrecursive_feedforward', 'dimension': 1920, 'layers': 3,
               'context_sec': config['forecast']['primary_context_sec'], 'scale': 'pilot',
               'initialization': 'scratch', 'observation_prior': prior, 'training_regime': 'natural',
               'learning_rate': lr, 'weight_decay': wd, 'loss_weights': weight,
               'pipeline': 'conservative', 'task': 'forced_simulation'}


def select_configuration(configurations,results,seeds):
    """Require every frozen seed; never replace an unfavorable failed seed."""
    ranked=[]
    for candidate in configurations:
        key=object_hash(candidate)
        rows=results.get(key,{})
        if set(rows)!=set(map(str,seeds)):raise ValueError('Incomplete or substituted screening seeds')
        scores=[rows[str(s)]['selection_scores']['neural_crps'] for s in seeds]
        if not np.isfinite(scores).all():raise ValueError('Nonfinite candidate score')
        ranked.append({'configuration':candidate,'configuration_sha256':key,
                       'seed_mean_neural_crps':float(np.mean(scores)),'screening_seeds':list(seeds),
                       'seed_scores':dict(zip(map(str,seeds),map(float,scores)))})
    if not ranked:raise ValueError('No candidate configurations')
    return min(ranked,key=lambda r:(r['seed_mean_neural_crps'],r['configuration_sha256'])),ranked


def bounded_candidates(config, kind, backbone=None):
    """Six balanced candidates, rather than the old 3x2x2 full product.

    Learning rates and decays are the source's candidate values. Auxiliary
    weights are existing engineering settings, allocated across those six
    trials instead of multiplying the budget. This is an implementation
    choice, not a candidate count specified in the study design.
    """
    source = (list(model_configurations(config, kind, backbone)) if backbone else
              list(nonrecursive_configurations(config, kind)))
    groups = {}
    for row in source:
        groups.setdefault((row['learning_rate'], row['weight_decay']), []).append(row)
    candidates = []
    for i, key in enumerate(sorted(groups)):
        rows = groups[key]
        candidates.append(rows[i % len(rows)])
    if len(candidates) != 6 or len({object_hash(c) for c in candidates}) != 6:
        raise ValueError('Expected six distinct registered learning-rate/decay candidates')
    return candidates


def required_primary(config):
    families = []
    # GRU is a full-model replication and a distinct neural-only comparator;
    # shared-driver and memory alternatives do not acquire another GRU search.
    for kind, backbone in [
        ('coupled', 'causal_transformer'),
        ('brain_only', 'causal_transformer'),
        ('shared_driver', 'causal_transformer'),
        ('memory_replacement', 'causal_transformer'),
        ('coupled', 'gated_recurrent'),
        ('brain_only', 'gated_recurrent')]:
        families.append({'id': kind + '-' + backbone, 'engine': 'original',
                         'configurations': bounded_candidates(config, kind, backbone)})
    for kind in ('feedforward_multimodal', 'drug_only', 'procedure_time_only',
                 'body_only', 'missingness_only', 'metadata_only'):
        families.append({'id': kind, 'engine': 'suite', 'configurations': bounded_candidates(config, kind)})
    return families



def plan(config, results=None):
    families = required_primary(config)
    screening = config["screening_seeds"]
    final = config["final_seeds"]
    if not screening or len(set(screening)) != len(screening) or len(set(final)) != len(final) or not set(screening) <= set(final):
        raise ValueError("Inconsistent seed sets")
    if results is not None and set(results) != {f["id"] for f in families}:
        raise ValueError("Expected one score set per family")
    for family in families:
        candidates = family["configurations"]
        if results is not None:
            scores = results[family["id"]]
            if set(scores) != {object_hash(c) for c in candidates}:
                raise ValueError("Candidate identities differ")
            winner, _ = select_configuration(candidates, scores, screening)
            candidates = [winner["configuration"]]
        for candidate in candidates:
            seeds = screening if results is None else [s for s in final if s not in screening]
            for seed in seeds:
                yield {"id": family["id"], "engine": family["engine"],
                       "candidate": object_hash(candidate), "spec": {**candidate, "seed": seed}}
