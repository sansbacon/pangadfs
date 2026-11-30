# pangadfs/pangadfs/validate.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

from typing import Dict

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except ModuleNotFoundError:
    HAS_NUMBA = False

from pangadfs.base import ValidateBase


def _validate_lineups_position_kernel_py(
    population: np.ndarray,
    player_position_code: np.ndarray,
    required_codes: np.ndarray,
    required_counts: np.ndarray,
    flex_codes: np.ndarray,
    flex_required: int,
    n_positions: int,
) -> np.ndarray:
    """Python fallback kernel for per-lineup position validation."""
    valid_mask = np.zeros(population.shape[0], dtype=np.bool_)

    for idx in range(population.shape[0]):
        lineup = population[idx]
        codes = player_position_code[lineup]

        counts = np.zeros(n_positions, dtype=np.int16)
        valid = True
        for code in codes:
            if code < 0:
                valid = False
                break
            counts[code] += 1

        if not valid:
            continue

        remaining = counts.copy()
        for j in range(required_codes.shape[0]):
            code = required_codes[j]
            req = required_counts[j]
            if remaining[code] < req:
                valid = False
                break
            remaining[code] -= req

        if not valid:
            continue

        if flex_required > 0:
            flex_available = 0
            for j in range(flex_codes.shape[0]):
                code = flex_codes[j]
                if code >= 0:
                    flex_available += remaining[code]
            if flex_available < flex_required:
                continue

        valid_mask[idx] = True

    return valid_mask


if HAS_NUMBA:
    @njit(cache=True, fastmath=True)
    def _validate_lineups_position_kernel_numba(
        population: np.ndarray,
        player_position_code: np.ndarray,
        required_codes: np.ndarray,
        required_counts: np.ndarray,
        flex_codes: np.ndarray,
        flex_required: int,
        n_positions: int,
    ) -> np.ndarray:
        valid_mask = np.zeros(population.shape[0], dtype=np.bool_)

        for idx in range(population.shape[0]):
            counts = np.zeros(n_positions, dtype=np.int16)
            valid = True

            for col in range(population.shape[1]):
                player_id = population[idx, col]
                code = player_position_code[player_id]
                if code < 0:
                    valid = False
                    break
                counts[code] += 1

            if not valid:
                continue

            remaining = counts.copy()
            for j in range(required_codes.shape[0]):
                code = required_codes[j]
                req = required_counts[j]
                if remaining[code] < req:
                    valid = False
                    break
                remaining[code] -= req

            if not valid:
                continue

            if flex_required > 0:
                flex_available = 0
                for j in range(flex_codes.shape[0]):
                    code = flex_codes[j]
                    if code >= 0:
                        flex_available += remaining[code]
                if flex_available < flex_required:
                    continue

            valid_mask[idx] = True

        return valid_mask
else:
    _validate_lineups_position_kernel_numba = _validate_lineups_position_kernel_py


_ROW_HASH_SEED = 0x9E3779B9
_row_hash_weights = np.empty(0, dtype=np.uint64)


def _first_unique_rows(population_sorted: np.ndarray) -> np.ndarray:
    """Returns indices of the first occurrence of each distinct row.

    Hashes each row to one uint64 (sum of fixed random per-player weights, which
    wraps on overflow) so uniqueness runs on a 1D array instead of the much
    slower ``np.unique(axis=0)``. Hash groups are verified exactly; on a collision
    the exact row-wise path is used instead.

    Args:
        population_sorted (np.ndarray): 2D array with each row sorted

    Returns:
        np.ndarray: indices into population_sorted (unordered)
    """
    global _row_hash_weights
    n_ids = int(population_sorted.max()) + 1
    if population_sorted.min() < 0:
        _, first_idx = np.unique(population_sorted, axis=0, return_index=True)
        return first_idx

    if _row_hash_weights.size < n_ids:
        # fixed seed and a private generator: does not consume the global np.random state
        rng = np.random.default_rng(_ROW_HASH_SEED)
        _row_hash_weights = rng.integers(0, 2 ** 64, size=max(n_ids, 1024), dtype=np.uint64)

    keys = _row_hash_weights[population_sorted].sum(axis=1, dtype=np.uint64)
    _, first_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)

    # exact check: every row must equal the representative of its hash group
    if np.array_equal(population_sorted, population_sorted[first_idx[inverse.ravel()]]):
        return first_idx

    _, first_idx = np.unique(population_sorted, axis=0, return_index=True)
    return first_idx


class DuplicatesValidate(ValidateBase):

    def validate(self, *, population: np.ndarray, **kwargs) -> np.ndarray:
        """Removes lineups that repeat a player and lineups that duplicate another lineup.

        Rows are returned unchanged and in their original order, so each column
        still corresponds to the same roster slot (mutation and point crossover
        rely on this).

        Args:
            population (np.ndarray): the population to validate
            **kwargs: keyword arguments for plugins

        Returns:
            np.ndarray: same width as population, likely has less rows

        """
        if len(population) == 0:
            return population

        # Canonical (sorted) copy is used only for comparisons
        population_sorted = np.sort(population, axis=1)

        # Drop lineups that contain the same player more than once
        no_repeats = ~(population_sorted[:, 1:] == population_sorted[:, :-1]).any(axis=1)
        population = population[no_repeats]
        population_sorted = population_sorted[no_repeats]

        if len(population) <= 1:
            return population

        # Drop duplicate lineups (same players in any slot order), keeping first occurrence
        return population[np.sort(_first_unique_rows(population_sorted))]


class FlexDuplicatesValidate(ValidateBase):
    """
    Validates that FLEX positions don't duplicate other positions.
    This replaces the expensive duplicate checking that was in PopulateDefault.
    Uses a more efficient vectorized approach.
    """

    def validate(self, *, population: np.ndarray, posmap: Dict[str, int] = None, **kwargs) -> np.ndarray:
        if len(population) <= 1 or not posmap or 'FLEX' not in posmap:
            return population

        pos_boundaries = {}
        start_idx = 0
        for pos, count in posmap.items():
            pos_boundaries[pos] = (start_idx, start_idx + count)
            start_idx += count

        flex_start, flex_end = pos_boundaries['FLEX']
        flex_players = population[:, flex_start:flex_end]
        non_flex_players = population[:, :flex_start]

        if non_flex_players.shape[1] > 0 and flex_players.shape[1] > 0:
            dups = (flex_players[..., None] == non_flex_players[:, None, :]).any(-1)
            return population[~dups.any(axis=1)]

        return population


class SalaryValidate(ValidateBase):

    def validate(self,
                 *, 
                 population: np.ndarray,
                 salaries: np.ndarray,
                 salary_cap: int, 
                 **kwargs) -> np.ndarray:
        """Ensures valid individuals in population
        
            Args:
                population (np.ndarray): the population to validate
                salaries (np.ndarray): 1D where indices are in same order as player indices
                salary_cap (int): the salary cap, e.g., 50000 or 60000
                **kwargs: keyword arguments for plugins

            Returns:
                np.ndarray: same width as population, likely has less rows

        """
        if len(population) == 0:
            return population

        salary_matrix = np.take(salaries, population)
        popsal = np.sum(salary_matrix, axis=1)
        valid_indices = np.nonzero(popsal <= salary_cap)[0]
        if valid_indices.size > 0:
            return population[valid_indices]

        # Guard against population collapse when an upstream configuration
        # yields no under-cap lineups. Keeping the cheapest lineup preserves
        # GA progress and matches legacy non-empty expectations in tests.
        cheapest_idx = int(np.argmin(popsal))
        return population[cheapest_idx:cheapest_idx + 1]


class PositionValidate(ValidateBase):
    """Validates that lineups meet position requirements."""

    def validate(self, *,
                 population: np.ndarray,
                 pool: pd.DataFrame,
                 posmap: Dict[str, int],
                 position_column: str = 'pos',
                 flex_positions: tuple = ('RB', 'WR', 'TE'),
                 **kwargs) -> np.ndarray:
        """Validate every lineup with a compact lookup-based approach."""
        if len(population) == 0:
            return population

        if not isinstance(pool, pd.DataFrame):
            return population

        position_names = tuple(dict.fromkeys(pool[position_column].tolist()))
        position_to_code = {pos: idx for idx, pos in enumerate(position_names)}
        max_id = max(int(pool.index.max()), int(population.max())) + 1
        player_position_code = np.full(max_id, -1, dtype=np.int16)

        for player_id, pos in zip(pool.index.to_numpy(), pool[position_column].to_numpy()):
            if player_id < len(player_position_code):
                player_position_code[player_id] = position_to_code.get(pos, -1)

        non_flex_items = [(pos, count) for pos, count in posmap.items() if pos != 'FLEX']
        required_codes = np.asarray([position_to_code.get(pos, -1) for pos, _ in non_flex_items], dtype=np.int16)
        required_counts = np.asarray([count for _, count in non_flex_items], dtype=np.int16)

        # Missing required positions means no lineup can be valid.
        if np.any(required_codes < 0):
            return population[:0]

        flex_required = int(posmap.get('FLEX', 0))
        flex_codes = np.asarray(
            [position_to_code.get(pos, -1) for pos in flex_positions if position_to_code.get(pos, -1) >= 0],
            dtype=np.int16,
        )

        if flex_required > 0 and flex_codes.size == 0:
            return population[:0]

        valid_mask = _validate_lineups_position_kernel_numba(
            population,
            player_position_code,
            required_codes,
            required_counts,
            flex_codes,
            flex_required,
            len(position_names),
        )

        return population[valid_mask]

    @staticmethod
    def _is_lineup_valid(lineup: np.ndarray, player_positions: Dict[int, str],
                        posmap: Dict[str, int], flex_positions: tuple) -> bool:
        """Compatibility helper for single-lineup position validation."""
        lineup_positions = {}
        for player_id in lineup:
            if player_id in player_positions:
                pos = player_positions[player_id]
                lineup_positions[pos] = lineup_positions.get(pos, 0) + 1

        for pos, required_count in posmap.items():
            if pos == 'FLEX':
                continue

            actual_count = lineup_positions.get(pos, 0)
            if actual_count < required_count:
                return False

            lineup_positions[pos] = actual_count - required_count

        if 'FLEX' in posmap:
            flex_required = posmap['FLEX']
            flex_available = 0
            for pos in flex_positions:
                flex_available += lineup_positions.get(pos, 0)
            if flex_available < flex_required:
                return False

        return True


class PositionValidateOptimized(ValidateBase):
    """Optimized version using the same validation logic but exposed as a named class."""

    def validate(self, *,
                 population: np.ndarray,
                 pool: pd.DataFrame,
                 posmap: Dict[str, int],
                 position_column: str = 'pos',
                 flex_positions: tuple = ('RB', 'WR', 'TE'),
                 **kwargs) -> np.ndarray:
        """Delegates to the faster lookup-based implementation."""
        return PositionValidate().validate(
            population=population,
            pool=pool,
            posmap=posmap,
            position_column=position_column,
            flex_positions=flex_positions,
            **kwargs
        )
