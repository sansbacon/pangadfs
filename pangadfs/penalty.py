# pangadfs/pangadfs/penalty.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

"""
# Penalty framework

Idea is to replace optimizer rules with penalties. Penalties can be negative (bad) or positive (good).
* Advantages 
    * Doesn't throw away reasonable options (125% ownership arbitrary) and is flexible.
    * Does not require absurdly complex optimizer rules.
    * Can easily layer penalties on top of each other.
* Disadvantages
    * Takes some fiddling to get the parameters correct.

# Possible penalties

* Individual ownership penalty (global or just high-owned)
* Cumulative ownership penalty (global or just high-owned)
* Distances (too many similar lineups)
* Diversity (another way of measuring too many similar lineups)
* Position combinations (QB vs DST, WR + own DST, etc.)

"""

import numpy as np
from pangadfs.base import PenaltyBase


class DistancePenalty(PenaltyBase):

    def penalty(self,
                *,
                population: np.ndarray,
                player_weights: np.ndarray = None) -> np.ndarray:
        """Calculates distance penalty for overlapping lineups
        
        Args:
            population (np.ndarray): the population
            player_weights (np.ndarray): optional per-player weighting vector where
                index == player ID. If provided, weighted one-hot vectors are used
                for distance calculation.

        Returns:
            np.ndarray: 1D array of float, one per individual. Standardized mean
                distance to the rest of the population: positive (good) for lineups
                far from the others, negative (bad) for lineups close to the others.
        """
        n_players = int(population.max()) + 1

        # one-hot encoded population
        # so, assume pool has ids 0, 1, 2, 3, 4
        # lineup is 1, 2
        # ohe would be [0, 1, 1, 0, 0] for that lineup
        ohe = np.zeros((population.shape[0], n_players), dtype=float)
        rows = np.repeat(np.arange(population.shape[0]), population.shape[1])
        np.add.at(ohe, (rows, population.ravel()), 1.0)

        if player_weights is not None:
            player_weights = np.asarray(player_weights, dtype=float)
            if player_weights.shape[0] < n_players:
                raise ValueError('player_weights must be at least population.max() + 1 in length')
            ohe = ohe * player_weights[:n_players]

        # pairwise euclidean distance via the Gram matrix: |a-b|^2 = |a|^2 + |b|^2 - 2ab
        sq_norms = np.einsum('ij,ij->i', ohe, ohe)
        sq_dist = sq_norms[:, None] + sq_norms[None, :] - 2.0 * (ohe @ ohe.T)
        dist = np.sqrt(np.maximum(sq_dist, 0.0))

        # mean distance from each lineup to every other lineup
        n = len(population)
        mean_dist = dist.sum(axis=1) / max(n - 1, 1)
        std = mean_dist.std()
        if std == 0:
            return np.zeros(n)
        return (mean_dist - mean_dist.mean()) / std


class DiversityPenalty(PenaltyBase):

    def penalty(self, *, population: np.ndarray) -> np.ndarray:
        """Calculates diversity penalty for overlapping lineups
        
        Args:
            population (np.ndarray): the population

        Returns:
            np.ndarray: 1D array of float

        """
        uniques = np.unique(population)
        a = (population[..., None] == uniques).sum(1)
        out = np.einsum('ij,kj->ik', a, a)
        diversity = np.sum(out, axis=1) / population.size
        return 0 - ((diversity - diversity.mean()) / diversity.std())


class OwnershipPenalty(PenaltyBase):

    def penalty(self, *, ownership: np.ndarray, base: float =3, boost: float = 2) -> np.ndarray:
        """Calculates penalties that are inverse to projected ownership
        
        Args:
            ownership (np.ndarray): 1D array of ownership
            base (int): the logarithm base, default 3
            boost (int): the constant to boost low-owned players
            
        Returns:
            np.ndarray: 1D array of penalties
            
        """
        return 0 - np.log(ownership) / np.log(base) + boost


