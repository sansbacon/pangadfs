# pangadfs/fitness_multioptimizer_field_ownership.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
from pangadfs.base import FitnessBase


class FitnessMultiOptimizerFieldOwnership(FitnessBase):
    """
    Fitness calculator for multi-objective optimization with field ownership.
    """

    def fitness(self,
                population_sets: np.ndarray,
                points: np.ndarray,
                ownership: np.ndarray,
                top_k: int,
                diversity_method: str,
                weights: tuple,
                strategy: str) -> np.ndarray:
        """
        Calculates the multi-objective fitness for each lineup set.
        
        Args:
            population_sets (np.ndarray): The population of lineup sets.
            points (np.ndarray): The points for each player.
            ownership (np.ndarray): The ownership for each player.
            top_k (int): The number of top lineups to consider for the score component.
            diversity_method (str): The method to calculate diversity.
            weights (tuple): The weights for (score, diversity, ownership).
            strategy (str): The ownership strategy ('contrarian', 'leverage', 'balanced').

        Returns:
            np.ndarray: The fitness score for each lineup set.
        """
        score_weight, diversity_weight, ownership_weight = weights

        # Calculate score component
        lineup_scores = np.sum(points[population_sets], axis=2)
        top_k_scores = np.sum(np.sort(lineup_scores, axis=1)[:, -top_k:], axis=1)
        total_scores = np.sum(lineup_scores, axis=1)
        score_component = top_k_scores + total_scores

        # Calculate diversity component
        diversity_component = self._calculate_diversity(population_sets, diversity_method)

        # Calculate ownership component
        ownership_component = self._calculate_ownership(population_sets, ownership, strategy)

        # Normalize components
        score_norm = self._normalize(score_component)
        diversity_norm = self._normalize(diversity_component)
        ownership_norm = self._normalize(ownership_component)

        # Combined fitness
        fitness = (score_weight * score_norm +
                   diversity_weight * diversity_norm +
                   ownership_weight * ownership_norm)
        
        return fitness

    @staticmethod
    def _calculate_diversity(population_sets: np.ndarray,
                             method: str,
                             max_chunk_elements: int = 2 ** 25) -> np.ndarray:
        """Calculates the mean pairwise diversity for each lineup set.

        Vectorized across sets; sets are processed in chunks so the
        (sets x lineups x lineups x slots x slots) comparison stays within
        roughly `max_chunk_elements` booleans.
        """
        n_sets, n_lineups, lineup_size = population_sets.shape
        diversity_scores = np.zeros(n_sets)

        if n_lineups <= 1:
            return diversity_scores

        triu_j, triu_k = np.triu_indices(n_lineups, k=1)
        per_set = n_lineups * n_lineups * lineup_size * (lineup_size if method == 'jaccard' else 1)
        chunk = max(1, max_chunk_elements // per_set)

        for start in range(0, n_sets, chunk):
            sets = population_sets[start:start + chunk]  # (c, L, K)

            if method == 'jaccard':
                # set semantics: count each player once per lineup
                sorted_sets = np.sort(sets, axis=2)
                first = np.ones(sorted_sets.shape, dtype=bool)
                first[:, :, 1:] = sorted_sets[:, :, 1:] != sorted_sets[:, :, :-1]
                sizes = first.sum(axis=2)  # (c, L)

                # shared[c, j, k, a]: player a of lineup j appears in lineup k
                shared = (sorted_sets[:, :, None, :, None] == sorted_sets[:, None, :, None, :]).any(axis=4)
                intersection = (shared & first[:, :, None, :]).sum(axis=3)  # (c, L, L)
                union = sizes[:, :, None] + sizes[:, None, :] - intersection

                inter_pairs = intersection[:, triu_j, triu_k]
                union_pairs = union[:, triu_j, triu_k]
                similarities = np.divide(inter_pairs, union_pairs,
                                         out=np.zeros(inter_pairs.shape),
                                         where=union_pairs > 0)
            else:
                # Hamming: overlap[j, k] = mean(lineup_j == lineup_k)
                eq = (sets[:, :, None, :] == sets[:, None, :, :]).mean(axis=3)
                similarities = eq[:, triu_j, triu_k]

            diversity_scores[start:start + chunk] = (1.0 - similarities).mean(axis=1)

        return diversity_scores

    @staticmethod
    def _calculate_ownership(population_sets: np.ndarray, ownership: np.ndarray, strategy: str) -> np.ndarray:
        """Calculates the ownership score for each lineup set based on the strategy."""
        lineup_ownerships = np.sum(ownership[population_sets], axis=2)
        
        if strategy == 'contrarian':
            # Lower total ownership is better
            return -np.sum(lineup_ownerships, axis=1)
        elif strategy == 'leverage':
            # For now, same as contrarian. Can be expanded.
            return -np.sum(lineup_ownerships, axis=1)
        elif strategy == 'balanced':
            # Reward variance in ownership across the set
            return np.var(lineup_ownerships, axis=1)
        return np.zeros(population_sets.shape[0])

    @staticmethod
    def _normalize(data: np.ndarray) -> np.ndarray:
        """Min-max normalization."""
        if np.all(data == data[0]):
            return np.ones_like(data)
        min_val = np.min(data)
        max_val = np.max(data)
        return (data - min_val) / (max_val - min_val)
