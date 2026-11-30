# pangadfs/tests/test_penalty.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np

from pangadfs.penalty import DistancePenalty


def test_distance_penalty_returns_1d():
    population = np.array([[0, 1, 2], [0, 1, 3], [4, 5, 6]])
    out = DistancePenalty().penalty(population=population)
    assert out.shape == (3,)


def test_distance_penalty_counts_player_zero():
    # rows differ only in whether player 0 is present
    population = np.array([[0, 1, 2], [3, 1, 2], [3, 1, 2]])
    out = DistancePenalty().penalty(population=population)
    assert not np.allclose(out, 0)


def test_distance_penalty_rewards_distant_lineups():
    population = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4], [7, 8, 9]])
    out = DistancePenalty().penalty(population=population)
    assert out.argmax() == 3
    assert out[3] > 0


def test_distance_penalty_identical_population():
    population = np.array([[0, 1, 2], [0, 1, 2]])
    out = DistancePenalty().penalty(population=population)
    assert np.array_equal(out, np.zeros(2))
