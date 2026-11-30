# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Performance

Measured at population 30,000 on the bundled NFL pool:

-   `multidimensional_shifting` uses a single vectorized NumPy pass instead of a per-row numba loop (whose `parallel=True` never parallelized): initial population 2.8s → 0.22s.
-   `DuplicatesValidate` dedupes lineups with an order-independent 64-bit hash (verified exactly, with a row-wise fallback on collision) instead of `np.unique(axis=0)`: validation chain 2.7x faster.
-   Diverse crossover compares each lineup to `n_candidates` (default 32) sampled partners in memory-bounded chunks instead of building an N x N overlap matrix (exhaustive when the population is small): 9.1s → 0.09s at 8,000 lineups, and usable at 30,000.
-   `OptimizeMultilineup` diverse selection keeps a running max-similarity array updated with one vectorized pass per selected lineup: 150 lineups 2.85s → 0.16s. Selections are identical to before.
-   `FlexDuplicatesValidate`, and the field-ownership optimizer's set diversity, set salary validation, set crossover, and fallback populate/mutate are vectorized or batched.
-   Net: a 20-generation `OptimizeDefault` run is ~5x faster (5.0s → 1.1s).

### Fixed

-   `PopulateDefault` produced 15-player lineups with the documented `'FLEX': 7` config. `posmap['FLEX']` is now the number of FLEX roster slots (use `'FLEX': 1` for DraftKings NFL); FLEX players are picked from extra sampled candidates so they don't repeat a player already in the lineup.
-   `DuplicatesValidate` returned row-sorted lineups, breaking the column-to-roster-slot alignment that mutation and point crossover rely on. It now returns original rows in original order.
-   `DuplicatesValidate` now also removes lineups that contain the same player twice (previously these passed validation and fitness counted the player twice).
-   `validate_positions` entry point pointed at a non-existent module, so `use_defaults=True` silently skipped position validation. Reinstall the package (`pip install -e .`) to refresh entry points.
-   Population size drifted every generation (grew ~20% with roulette, shrank with tournament). `OptimizeDefault` now breeds `population_size` offspring and trims back to `population_size`, always keeping the elite.
-   `SelectDefault`: tournament selection now honors `n` and draws random contenders (previously compared adjacent rows and returned `len / tournament_size` rows); SUS returns exactly `n` rows; roulette/SUS handle negative fitness; scaled handles constant fitness; scaled/rank no longer error when `n` exceeds the number of non-zero weights.
-   `OptimizeMultilineup` with `target_lineups=1` returned the last generation's best lineup paired with the overall best score.
-   `OptimizeMultilineup` diverse selection now takes the fittest lineup that meets the diversity threshold instead of the least-overlapping lineup regardless of score.
-   `DistancePenalty` ignored player 0, returned an N x N matrix, and had its sign inverted. It now returns one standardized value per lineup (positive = far from other lineups).
-   `GeneticAlgorithm` returned `None` when every plugin in a namespace failed (or none was configured); it now raises `RuntimeError` chained to the plugin's exception. `MutateDefault.mutate` accepts `**kwargs`.
-   Profiler no longer starts a generation timer on the iteration where the stop criteria ends the loop.
-   `FitnessMultiOptimizerFieldOwnership` Jaccard diversity crashed with NumPy 2.x (`np.unique` now returns a 2D inverse).

## [0.3.0] - 2025-07-24

### Added

-   `OptimizeMultiOptimizerFieldOwnership` optimizer to balance score, diversity, and field ownership strategy.
-   `FitnessMultiOptimizerFieldOwnership` fitness calculator for the new optimizer.
-   Example usage of the new optimizer in `pangadfs/app/multilineup_app.py`.
-   Documentation for the new optimizer and fitness function.
