# pangadfs/pangadfs/sampling.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

"""Probabilistic sampling utilities for population generation."""

from typing import Iterable, Tuple
import numpy as np


def multidimensional_shifting(
    elements: Iterable,
    num_samples: int,
    sample_size: int,
    probs: Iterable
) -> np.ndarray:
    """High-performance probabilistic sampling using random shifting.

    Based on https://medium.com/ibm-watson/incredibly-fast-random-sampling-in-python-baf154bd836a
    Fully vectorized with float32 arithmetic. Each row contains `sample_size`
    distinct elements. Uses the global ``np.random`` state, so ``np.random.seed``
    makes results reproducible.

    Args:
        elements: Iterable to sample from (DataFrame index, array, etc.)
        num_samples: Number of sample rows to generate.
        sample_size: Number of items to select per row.
        probs: Probability vector, same length as elements.

    Returns:
        np.ndarray of shape (num_samples, sample_size)
    """
    if hasattr(elements, 'to_numpy'):
        elements = elements.to_numpy()
    else:
        elements = np.asarray(elements)

    probs = np.asarray(probs, dtype=np.float32)

    # A vectorized numpy argpartition over the whole (num_samples, n) matrix is
    # ~10-25x faster than a per-row numba loop for typical DFS pool sizes.
    rand = np.random.random((num_samples, probs.size)).astype(np.float32)
    rand /= rand.sum(axis=1, keepdims=True)
    rand -= probs
    idx = np.argpartition(rand, sample_size - 1, axis=1)[:, :sample_size]
    return elements[idx]


def parents(population: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evenly splits population into two groups for crossover.

    Args:
        population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.

    Returns:
        Tuple[np.ndarray, np.ndarray]: population split into two equal-size arrays
    """
    fathers, mothers = np.array_split(population, 2)
    size = min(len(fathers), len(mothers))
    return fathers[:size], mothers[:size]
