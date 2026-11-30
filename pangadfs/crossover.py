# pangadfs/pangadfs/crossover.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

from typing import Tuple
import numpy as np

from pangadfs.base import CrossoverBase
from pangadfs.sampling import parents


class CrossoverDefault(CrossoverBase):

    def _diverse(self,
                 *,
                 population: np.ndarray,
                 n_candidates: int = 32,
                 chunk_size: int = 4096,
                 **kwargs) -> np.ndarray:
        """Diverse crossover of individuals in population.

        Pairs each individual with the most-diverse partner (least overlap)
        among `n_candidates` randomly drawn candidates, then performs uniform
        crossover between the pairs. Sampling candidates keeps time and memory
        linear in population size instead of building an N x N overlap matrix.

        Args:
            population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.
            n_candidates (int): candidate partners evaluated per individual, default 32
            chunk_size (int): rows processed at a time to bound memory, default 4096
            **kwargs: Arbitrary keyword arguments

        Returns:
            np.ndarray: offspring from diverse-pair uniform crossover

        """
        n = len(population)
        if n < 2:
            return population.copy()

        # small populations: consider every other individual (exact most-diverse partner)
        exhaustive = n_candidates >= n - 1
        n_candidates = n - 1 if exhaustive else max(1, n_candidates)
        partner_idx = np.empty(n, dtype=np.int64)

        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            rows = np.arange(start, stop)

            # candidates come from the other n - 1 individuals (values >= own index shift past self)
            if exhaustive:
                cand = np.broadcast_to(np.arange(n - 1), (stop - start, n - 1)).copy()
            else:
                cand = np.random.randint(0, n - 1, size=(stop - start, n_candidates))
            cand += cand >= rows[:, None]

            # overlap[i, c] = number of shared players between row i and candidate c
            overlap = (
                population[rows][:, None, :, None] == population[cand][:, :, None, :]
            ).sum(axis=(2, 3))

            # random tie-breaking among equally diverse candidates
            noise = np.random.random(overlap.shape) * 0.01
            best = np.argmin(overlap + noise, axis=1)
            partner_idx[start:stop] = cand[np.arange(stop - start), best]

        # Uniform crossover between each individual and its diverse partner
        partners = population[partner_idx]
        choice = np.random.randint(2, size=population.size).reshape(population.shape).astype(bool)
        return np.where(choice, population, partners)

    def _one_point(self, *, population: np.ndarray, point: int = 3, **kwargs) -> np.ndarray:
        """Crosses over individuals in population at a single point.
        
        Args:
            population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.
            point (int): the crossover point, default 3
            **kwargs: Arbitrary keyword arguments
        
        Returns:
            np.ndarray: concatenation of two offspring

        """
        fathers, mothers = parents(population)
        child1 = np.hstack((fathers[:, 0:point], mothers[:, point:]))
        child2 = np.hstack((mothers[:, 0:point], fathers[:, point:]))
        return np.vstack((child1, child2))

    def _two_point(self, *, population: np.ndarray, points: Tuple[int] = (3, 7), **kwargs) -> np.ndarray:
        """Crosses over individuals in population at two points.
        
        Args:
            population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.
            points (Tuple[int]): the crossover points, default (3, 7)
            **kwargs: Arbitrary keyword arguments    
    
        Returns:
            np.ndarray: concatenation of two offspring

        """
        fathers, mothers = parents(population)
        point1, point2 = points
        child1 = np.hstack((fathers[:, 0:point1], 
                            mothers[:, point1:point2],
                            fathers[:, point2:]))
        child2 = np.hstack((mothers[:, 0:point1], 
                            fathers[:, point1:point2],
                            mothers[:, point2:]))
        return np.vstack((child1, child2))

    def _uniform(self, *, population: np.ndarray, **kwargs) -> np.ndarray:
        """Uniform crossover of individuals in population.
        
        Args:
            population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.
            **kwargs: Arbitrary keyword arguments

        Returns:
            np.ndarray: concatenation of two offspring

        """     
        fathers, mothers = parents(population)
        choice = np.random.randint(2, size=fathers.size).reshape(fathers.shape).astype(bool)   
        return np.vstack((np.where(choice, fathers, mothers), np.where(choice, mothers, fathers)))

    def crossover(self, *, population: np.ndarray, method: str = 'uniform', **kwargs) -> np.ndarray:
        """Crossover individuals in population.
        
        Args:
            population (np.ndarray): the population to crossover. Shape is n_individuals x n_chromosomes.
            method (str): crossover method, 'uniform', 'diverse', 'one_point', or 'two_point'.
            **kwargs: Arbitrary keyword arguments

        Returns:
            np.ndarray: concatenation of two offspring

        """     
        dispatch = {
            'uniform': self._uniform,
            'diverse': self._diverse,
            'one_point': self._one_point,
            'two_point': self._two_point
        }        

        return dispatch.get(method, self._uniform)(population=population, **kwargs)
