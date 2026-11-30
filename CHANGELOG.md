# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

-   `PopulateDefault` produced 15-player lineups with the documented `'FLEX': 7` config. `posmap['FLEX']` is now the number of FLEX roster slots (use `'FLEX': 1` for DraftKings NFL); FLEX players are picked from extra sampled candidates so they don't repeat a player already in the lineup.
-   `DuplicatesValidate` returned row-sorted lineups, breaking the column-to-roster-slot alignment that mutation and point crossover rely on. It now returns original rows in original order.
-   `DuplicatesValidate` now also removes lineups that contain the same player twice (previously these passed validation and fitness counted the player twice).
-   `validate_positions` entry point pointed at a non-existent module, so `use_defaults=True` silently skipped position validation. Reinstall the package (`pip install -e .`) to refresh entry points.

## [0.3.0] - 2025-07-24

### Added

-   `OptimizeMultiOptimizerFieldOwnership` optimizer to balance score, diversity, and field ownership strategy.
-   `FitnessMultiOptimizerFieldOwnership` fitness calculator for the new optimizer.
-   Example usage of the new optimizer in `pangadfs/app/multilineup_app.py`.
-   Documentation for the new optimizer and fitness function.
