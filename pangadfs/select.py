# pangadfs/pangadfs/select.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np
from pangadfs.base import SelectBase


def _selection_weights(values: np.ndarray) -> np.ndarray:
    """Converts non-negative scores to probabilities, falling back to uniform.

    Args:
        values (np.ndarray): 1D array of non-negative scores

    Returns:
        np.ndarray: 1D array of probabilities that sums to 1
    """
    values = np.asarray(values, dtype=float)
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(len(values), 1.0 / len(values))
    return values / total


def _shift_nonnegative(fitness: np.ndarray) -> np.ndarray:
    """Shifts fitness so the minimum is zero when any value is negative."""
    fitness = np.asarray(fitness, dtype=float)
    fmin = fitness.min()
    return fitness - fmin if fmin < 0 else fitness


def _choice(n_elements: int, n: int, weights: np.ndarray, replace: bool) -> np.ndarray:
    """np.random.choice that falls back to replacement when too few non-zero weights."""
    if not replace and n > np.count_nonzero(weights):
        replace = True
    return np.random.choice(n_elements, size=n, replace=replace, p=weights)


class SelectDefault(SelectBase):

    def _fittest(self,
                 *,
                 population: np.ndarray, 
                 population_fitness: np.ndarray,
                 n: int,
                 **kwargs) -> np.ndarray:
        """n-fittest selection of individuals in population. 
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        # argpartition produces an unsorted rearrangement
        # use negative parameter and slice to get top n values
        return population[np.argpartition(population_fitness, -n, axis=0)][-n:]

    def _rank(self, 
               *, 
               population: np.ndarray, 
               population_fitness: np.ndarray,
               n: int,
               **kwargs) -> np.ndarray:
        """Rank selection of individuals in population. 
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        elements = len(population)
        temp = population_fitness.argsort()
        ranks = np.empty_like(temp)
        ranks[temp] = np.arange(1, elements + 1)
        weights = ranks / ranks.sum()
        return population[_choice(elements, n, weights, replace=False)]

    def _roulette_wheel(self, 
                        *, 
                        population: np.ndarray, 
                        population_fitness: np.ndarray,
                        n: int,
                        **kwargs) -> np.ndarray:
        """Select individuals in population using stochastic universal sampling, which samples without replacement.
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        # alternative implementation if np.random.choice changes
        # fitness_cumsum = fitness.cumsum()   # the "roulette wheel"
        # fitness_sum = fitness_cumsum[-1]    # sum of all fitness values (size of the wheel)
        # sampled_values = np.random.random(size) * fitness_sum
        # For each sampled value, get the corresponding roulette wheel slot
        # selected = np.searchsorted(fitness_cumsum, sampled_values)
        # return selected
        weights = _selection_weights(_shift_nonnegative(population_fitness))
        return population[np.random.choice(len(population_fitness), size=n, replace=True, p=weights)]

    def _scaled(self, 
               *, 
               population: np.ndarray, 
               population_fitness: np.ndarray,
               n: int,
               **kwargs) -> np.ndarray:
        """Select individuals in population using scaled fitness.
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        fitness_range = population_fitness.max() - population_fitness.min()
        if fitness_range > 0:
            scaled = (population_fitness - population_fitness.min()) / fitness_range
        else:
            scaled = np.ones(len(population_fitness))
        weights = _selection_weights(scaled)
        return population[_choice(len(population), n, weights, replace=False)]

    def _sus(self, 
             *, 
             population: np.ndarray, 
             population_fitness: np.ndarray,
             n: int,
             **kwargs) -> np.ndarray:
        """Select individuals in population using stochastic universal sampling, which samples without replacement.
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        # cumsum creates the roulette wheel
        # is order-insensitive: if 1st element largest, starts there
        fitness_cumsum = _selection_weights(_shift_nonnegative(population_fitness)).cumsum()

        # so if n is 10, pointers are spaced 0.1 apart on a wheel of size 1
        step = 1.0 / n
        start = np.random.random() * step

        # exactly n evenly-spaced pointers (np.arange with a float step can yield n + 1)
        selectors = start + step * np.arange(n)

        # Find indices where selectors should be inserted to maintain order.
        # so if fitness is 1, 2, 3, 4, 5 and selectors 1.2 and 3.1
        # np.searchsorted would be [1, 3]
        # clip guards against float rounding at the end of the wheel
        idx = np.searchsorted(fitness_cumsum, selectors, side='right')
        return population[np.minimum(idx, len(population) - 1)]
     
    def _tournament(self, 
                    *, 
                    population: np.ndarray, 
                    population_fitness: np.ndarray,
                    n: int,
                    tournament_size: int = 2,
                    **kwargs) -> np.ndarray:
        """Tournament selection of individuals in population. 
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select (one per tournament)
            tournament_size (int): number of individuals to compete against each other
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        # n tournaments, each between randomly drawn contenders, so row order doesn't matter
        contenders = np.random.randint(0, len(population_fitness), size=(n, tournament_size))
        winners = contenders[np.arange(n), np.argmax(population_fitness[contenders], axis=1)]
        return population[winners]

    def select(self, 
               *, 
               population: np.ndarray, 
               population_fitness: np.ndarray,
               n: int,
               method: str = 'roulette',
               **kwargs) -> np.ndarray:
        """Select individuals in population using specified method.
        
        Args:
            population (np.ndarray): the population to mutate. Shape is n_individuals x n_chromosomes.
            population_fitness (np.ndarray): the population fitness. Is a 1D array same length as population.
            n (int): total number of individuals to select
            method (str): 'roulette', 'su', 'scaled'; default 'roulette'
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: selected population

        """
        dispatch = {
            'roulette': self._roulette_wheel,
            'sus': self._sus,
            'rank': self._rank,
            'tournament': self._tournament,
            'scaled': self._scaled,
            'fittest': self._fittest
        }        

        params = {
            'population': population,
            'population_fitness': population_fitness,
            'n': n
        }

        return dispatch.get(method, self._roulette_wheel)(**params, **kwargs)
