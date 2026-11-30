# pangadfs/tests/test_sampling.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np

from pangadfs.sampling import multidimensional_shifting


def test_shape_and_distinct_rows():
    elements = np.arange(100, 150)
    probs = np.random.random(50)
    probs /= probs.sum()
    out = multidimensional_shifting(elements, 1000, 7, probs)
    assert out.shape == (1000, 7)
    assert np.isin(out, elements).all()
    assert (np.diff(np.sort(out, axis=1), axis=1) > 0).all()


def test_reproducible_with_global_seed():
    probs = np.full(20, 1 / 20)
    np.random.seed(42)
    a = multidimensional_shifting(np.arange(20), 50, 3, probs)
    np.random.seed(42)
    b = multidimensional_shifting(np.arange(20), 50, 3, probs)
    assert np.array_equal(a, b)


def test_higher_probability_sampled_more_often():
    probs = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
    out = multidimensional_shifting(np.arange(5), 20000, 1, probs)
    counts = np.bincount(out.ravel(), minlength=5)
    assert counts[0] > counts[1] > counts[2]
