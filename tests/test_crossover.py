# pangadfs/tests/test_crossover.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
import pytest

from pangadfs.crossover import *
from pangadfs.fitness import FitnessDefault


def test_crossover_default(pop):
    newpop = CrossoverDefault().crossover(population=pop, method='uniform')
    assert isinstance(newpop, np.ndarray)
    assert newpop.dtype == 'int64'


def test_crossover_diverse(pop):
    newpop = CrossoverDefault().crossover(population=pop, method='diverse')
    assert isinstance(newpop, np.ndarray)
    assert newpop.dtype == 'int64'


def test_crossover_single_point():
    """Tests crossover single point"""
    pop2 = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        [2, 1, 3, 9, 10, 11, 12, 6, 5],
        [7, 2, 4, 7, 8, 6, 7, 8, 9],
        [6, 1, 3, 13, 15, 10, 12, 6, 5]
    ])

    expected = np.array([
       [ 1,  2,  3,  7,  8,  6,  7,  8,  9],
       [ 2,  1,  3, 13, 15, 10, 12,  6,  5],
       [ 7,  2,  4,  4,  5,  6,  7,  8,  9],
       [ 6,  1,  3,  9, 10, 11, 12,  6,  5]
    ])

    newpop = CrossoverDefault().crossover(population=pop2, method='one_point')
    assert np.array_equal(newpop, expected)
    

def test_crossover_two_point():
    """Tests crossover two point"""
    pop2 = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        [2, 1, 3, 9, 10, 11, 12, 6, 5],
        [7, 2, 4, 7, 8, 6, 7, 11, 10],
        [6, 1, 3, 13, 15, 10, 12, 19, 20]
    ])

    expected = np.array([
       [ 1,  2,  3,  7,  8,  6,  7,  8,  9],
       [ 2,  1,  3, 13, 15, 10, 12,  6,  5],
       [ 7,  2,  4,  4,  5,  6,  7,  11,  10],
       [ 6,  1,  3,  9, 10, 11, 12,  19,  20]
    ])

    newpop = CrossoverDefault().crossover(population=pop2, method='two_point')
    assert np.array_equal(newpop, expected)


def test_crossover_diverse_genes_come_from_self_or_another_row():
    rng = np.random.default_rng(0)
    pop = np.array([rng.choice(200, 9, replace=False) for _ in range(500)])
    out = CrossoverDefault().crossover(population=pop, method='diverse', chunk_size=64)
    assert out.shape == pop.shape
    # every offspring slot is its own gene or the same slot's gene from some row
    from_any_row = (out[:, None, :] == pop[None, :, :]).any(axis=1)
    assert from_any_row.all()


def test_crossover_diverse_picks_least_overlapping_partner():
    # rows 0-2 share 4 of 5 players; row 3 shares none with them
    pop = np.array([
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 5],
        [0, 1, 2, 3, 6],
        [10, 11, 12, 13, 14],
    ])
    for seed in range(10):
        np.random.seed(seed)
        # n_candidates=3 lets every row consider all others; partner of rows 0-2 must be row 3
        out = CrossoverDefault().crossover(population=pop, method='diverse', n_candidates=3)
        for i in range(3):
            assert ((out[i] == pop[i]) | (out[i] == pop[3])).all()


@pytest.mark.skip
def test_crossover_ox1(p):
    newpop = CrossoverDefault().crossover(population=p, method='ordered')
    assert isinstance(newpop, np.ndarray)
    assert newpop.dtype == 'int64'

