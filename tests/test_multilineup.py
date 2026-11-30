# pangadfs/tests/test_multilineup.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
import pytest

from pangadfs.ga import GeneticAlgorithm
from pangadfs.optimize import OptimizeMultilineup
from pangadfs.fitness_multioptimizer_field_ownership import FitnessMultiOptimizerFieldOwnership
from pangadfs.optimize_multioptimizer_field_ownership import OptimizeMultiOptimizerFieldOwnership
from pangadfs.pool import PoolDefault
from pangadfs.pospool import PospoolDefault
from pangadfs.populate import PopulateDefault
from pangadfs.validate import SalaryValidate, DuplicatesValidate, PositionValidate


def _lineups(n, k=9, players=120, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(players, k, replace=False) for _ in range(n)])


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def _reference_select(population, fitness, target, min_overlap_threshold):
    """Straightforward greedy reference using Python sets."""
    order = list(np.argsort(fitness, kind='stable')[::-1])
    selected = [order[0]]
    threshold = max(min_overlap_threshold, 0.6)
    while len(selected) < target:
        avail = [i for i in order if i not in selected]
        if not avail:
            break
        maxsim = {i: max(_jaccard(population[i], population[s]) for s in selected) for i in avail}
        ok = [i for i in avail if maxsim[i] <= 1 - threshold]
        if ok:
            selected.append(ok[0])
        elif threshold > 0.1:
            threshold *= 0.5
        else:
            selected.append(min(avail, key=lambda i: (maxsim[i], order.index(i))))
    return selected


@pytest.mark.parametrize('target', [1, 5, 40])
def test_select_diverse_lineups_matches_reference(target):
    population = _lineups(300)
    fitness = np.random.default_rng(1).random(300)
    lineups, scores, _ = OptimizeMultilineup()._select_diverse_lineups(
        population, fitness, target, 0.2, 0.4, 'jaccard')
    expected = _reference_select(population, fitness, target, 0.4)
    assert np.array_equal(np.array(lineups), population[expected])
    assert np.allclose(scores, fitness[expected])


def test_set_diversity_matches_pairwise_reference():
    sets = np.random.default_rng(2).integers(0, 40, size=(30, 8, 9))

    def ref(method):
        out = []
        for s in sets:
            vals = []
            for j in range(len(s)):
                for k in range(j + 1, len(s)):
                    if method == 'jaccard':
                        vals.append(1 - _jaccard(s[j], s[k]))
                    else:
                        vals.append(1 - np.mean(s[j] == s[k]))
            out.append(np.mean(vals))
        return np.array(out)

    for method in ('jaccard', 'hamming'):
        # small chunk size forces multiple chunks
        got = FitnessMultiOptimizerFieldOwnership._calculate_diversity(sets, method, max_chunk_elements=10_000)
        assert np.allclose(got, ref(method))


def test_validate_lineup_sets_keeps_only_fully_valid_sets():
    salaries = np.array([10, 20, 30, 40])
    sets = np.array([
        [[0, 1], [0, 2]],   # 30, 40  -> valid at cap 50
        [[0, 1], [2, 3]],   # 30, 70  -> invalid
        [[1, 2], [0, 3]],   # 50, 50  -> valid
    ])
    out = OptimizeMultiOptimizerFieldOwnership._validate_lineup_sets(sets, salaries, 50)
    assert np.array_equal(out, sets[[0, 2]])


def test_field_ownership_optimizer_end_to_end(test_directory):
    np.random.seed(0)
    ctx = {
        'ga_settings': {
            'csvpth': test_directory / 'test_pool.csv', 'n_generations': 3, 'population_size': 30,
            'stop_criteria': 10, 'points_column': 'proj', 'salary_column': 'salary',
            'position_column': 'pos', 'target_lineups': 5, 'mutation_rate': 0.2,
        },
        'site_settings': {
            'salary_cap': 50000, 'flex_positions': ('RB', 'WR', 'TE'),
            'posmap': {'QB': 1, 'RB': 2, 'WR': 3, 'TE': 1, 'DST': 1, 'FLEX': 1},
            'posfilter': {'QB': 12, 'RB': 8, 'WR': 6, 'TE': 5, 'DST': 4, 'FLEX': 6},
        },
    }
    ga = GeneticAlgorithm(ctx=ctx, plugins={
        'pool': PoolDefault(), 'pospool': PospoolDefault(), 'populate': PopulateDefault(),
        'validate': [SalaryValidate(), DuplicatesValidate(), PositionValidate()],
    })
    result = OptimizeMultiOptimizerFieldOwnership().optimize(ga=ga)
    assert result['population'].shape[1:] == (5, 9)
    assert len(result['lineups']) == 5
    assert all(len(lineup) == 9 for lineup in result['lineups'])
