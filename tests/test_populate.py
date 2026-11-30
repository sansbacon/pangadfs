# pangadfs/tests/test_populate.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
import pytest

from pangadfs.populate import *
from pangadfs.populate import _pick_flex


def test_populate_default(pp, pm):
    size = 5
    population = PopulateDefault().populate(
      pospool=pp, posmap=pm, population_size=size
    )
    assert isinstance(population, np.ndarray)
    assert len(population) == size


def test_populate_lineup_width_matches_roster_slots(pp, pm):
    population = PopulateDefault().populate(
      pospool=pp, posmap=pm, population_size=50
    )
    assert population.shape == (50, sum(pm.values()))


def test_populate_flex_avoids_players_already_in_lineup(pp, pm):
    population = PopulateDefault().populate(
      pospool=pp, posmap=pm, population_size=500
    )
    flex = population[:, -pm['FLEX']:]
    non_flex = population[:, :-pm['FLEX']]
    repeats = (flex[:, :, None] == non_flex[:, None, :]).any(axis=(1, 2))
    # 7 distinct candidates vs. 6 flex-eligible non-FLEX players: a free candidate always exists
    assert not repeats.any()


def test_pick_flex_prefers_first_non_duplicate():
    non_flex = np.array([[1, 2, 3], [4, 5, 6]])
    candidates = np.array([[2, 9, 8], [7, 4, 5]])
    out = _pick_flex(non_flex, candidates, 1)
    assert np.array_equal(out, np.array([[9], [7]]))