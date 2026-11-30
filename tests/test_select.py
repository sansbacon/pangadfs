# pangadfs/tests/test_select.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
import pytest

from pangadfs.select import SelectDefault
from pangadfs.fitness import FitnessDefault


def test_select_default(p, pop):
    points = p['proj'].values
    fitness = FitnessDefault().fitness(
      population=pop, points=points
    )

    params = {
      'population': pop,
      'population_fitness': fitness,
      'n': len(pop) // 2
    }

    for method in ('roulette', 'sus', 'scaled', 'rank', 'tournament'):
        newparams = {**params, **{'method': method}}
        newpop = SelectDefault().select(**newparams)
        assert isinstance(newpop, np.ndarray)
        assert newpop.dtype == 'int64'
        assert len(newpop) == len(pop) // 2


@pytest.mark.parametrize('n', [7, 50, 150])
def test_select_returns_exactly_n(n):
    population = np.arange(200).reshape(100, 2)
    fitness = np.linspace(1, 100, 100)
    for method in ('roulette', 'sus', 'scaled', 'rank', 'tournament'):
        out = SelectDefault().select(
          population=population, population_fitness=fitness, n=n, method=method
        )
        assert len(out) == n, method


def test_tournament_is_independent_of_row_order():
    # fittest rows stacked first (as when elites precede offspring)
    population = np.arange(1000).reshape(1000, 1)
    fitness = np.arange(1000)[::-1].astype(float)
    out = SelectDefault().select(
      population=population, population_fitness=fitness, n=500, method='tournament'
    )
    # winners should come from across the population, not only adjacent elite pairs
    assert out.max() > 500


@pytest.mark.parametrize('method', ['roulette', 'sus', 'scaled', 'rank', 'tournament'])
def test_select_handles_negative_and_constant_fitness(method):
    population = np.arange(20).reshape(10, 2)
    for fitness in (np.linspace(-5, 5, 10), np.full(10, 3.0), np.full(10, -3.0)):
        out = SelectDefault().select(
          population=population, population_fitness=fitness, n=10, method=method
        )
        assert out.shape == (10, 2)


def test_sus_never_selects_zero_fitness():
    population = np.arange(10).reshape(10, 1)
    fitness = np.array([0, 0, 5, 0, 0, 5, 0, 0, 0, 0], dtype=float)
    out = SelectDefault().select(
      population=population, population_fitness=fitness, n=10, method='sus'
    )
    assert set(out.ravel()) <= {2, 5}
