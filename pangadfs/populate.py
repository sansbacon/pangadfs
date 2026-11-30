# pangadfs/pangadfs/populate.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

from typing import Dict

import numpy as np

from pangadfs.base import PopulateBase
from pangadfs.sampling import multidimensional_shifting


# Extra FLEX candidates sampled per lineup so a non-duplicate is almost always available
FLEX_CANDIDATE_BUFFER = 6


def _pick_flex(non_flex: np.ndarray, flex_candidates: np.ndarray, flex_count: int) -> np.ndarray:
    """Picks the first `flex_count` FLEX candidates per row that are not already in the row.

    Rows with too few non-duplicate candidates fall back to the leading candidates;
    the duplicates validator removes those lineups later.

    Args:
        non_flex (np.ndarray): shape (n, k), the non-FLEX players for each lineup
        flex_candidates (np.ndarray): shape (n, c), sampled FLEX candidates (distinct within a row)
        flex_count (int): number of FLEX slots to fill

    Returns:
        np.ndarray: shape (n, flex_count)
    """
    if non_flex.shape[1] == 0:
        return flex_candidates[:, :flex_count]

    # dup[i, j] is True when candidate j is already in row i
    dup = (flex_candidates[:, :, None] == non_flex[:, None, :]).any(axis=2)

    # stable argsort puts non-duplicates first while preserving sampled order
    order = np.argsort(dup, axis=1, kind='stable')[:, :flex_count]
    return np.take_along_axis(flex_candidates, order, axis=1)


class PopulateDefault(PopulateBase):

    def populate(self,
                 *,
                 pospool,
                 posmap: Dict[str, int],
                 population_size: int,
                 probcol: str='prob',
                 **kwargs) -> np.ndarray:
        """Creates individuals in population

        Args:
            pospool (Dict[str, DataFrame]): pool split into positions
            posmap (Dict[str, int]): positions & accompanying roster slots.
                Each value is the number of roster slots, including FLEX
                (e.g. a DraftKings NFL lineup uses 'FLEX': 1).
            population_size (int): number of individuals to create
            probcol (str): the dataframe column with probabilities
            **kwargs: keyword arguments

        Returns:
            ndarray of size (population_size, sum(posmap.values()))

        """
        non_flex_samples = [
            multidimensional_shifting(pospool[pos].index, population_size, n, pospool[pos][probcol])
            for pos, n in posmap.items() if pos != 'FLEX'
        ]

        if non_flex_samples:
            pop = np.concatenate(non_flex_samples, axis=1)
        else:
            pop = np.empty((population_size, 0), dtype=np.int64)

        flex_count = posmap.get('FLEX', 0)
        if flex_count <= 0:
            return pop

        # Sample extra FLEX candidates, then keep the first ones not already in the lineup
        flex_pool = pospool['FLEX']
        n_candidates = min(len(flex_pool), flex_count + FLEX_CANDIDATE_BUFFER)
        flex_candidates = multidimensional_shifting(
            flex_pool.index, population_size, n_candidates, flex_pool[probcol]
        )
        flex_sample = _pick_flex(pop, flex_candidates, flex_count)
        return np.column_stack((pop, flex_sample))
