# pangadfs/tests/test_validate.py
# -*- coding: utf-8 -*-
# Copyright (C) 2020 Eric Truett
# Licensed under the MIT License

import numpy as np

from pangadfs.validate import DuplicatesValidate, PositionValidate


def test_duplicates_validate_removes_repeated_players():
    population = np.array([
        [1, 2, 3],
        [4, 4, 5],   # repeats player 4
        [6, 7, 6],   # repeats player 6
    ])
    out = DuplicatesValidate().validate(population=population)
    assert np.array_equal(out, np.array([[1, 2, 3]]))


def test_duplicates_validate_removes_duplicate_lineups_in_any_order():
    population = np.array([
        [1, 2, 3],
        [3, 2, 1],   # same players as row 0
        [4, 5, 6],
    ])
    out = DuplicatesValidate().validate(population=population)
    assert np.array_equal(out, np.array([[1, 2, 3], [4, 5, 6]]))


def test_duplicates_validate_preserves_slot_order_and_row_order():
    population = np.array([
        [9, 1, 5],
        [2, 8, 0],
        [7, 3, 4],
    ])
    out = DuplicatesValidate().validate(population=population)
    assert np.array_equal(out, population)


def test_default_validators_reject_lineups_with_repeated_players(p, pm):
    # Lineup in posmap order (QB, RB, RB, WR, WR, WR, TE, DST, FLEX)
    # with the FLEX slot repeating the first RB.
    pos = p['pos']
    qb, = pos.index[pos == 'QB'][:1]
    rb1, rb2 = pos.index[pos == 'RB'][:2]
    wr1, wr2, wr3 = pos.index[pos == 'WR'][:3]
    te, = pos.index[pos == 'TE'][:1]
    dst, = pos.index[pos == 'DST'][:1]
    valid = [qb, rb1, rb2, wr1, wr2, wr3, te, dst, pos.index[pos == 'RB'][2]]
    repeated = [qb, rb1, rb2, wr1, wr2, wr3, te, dst, rb1]
    population = np.array([valid, repeated])

    out = DuplicatesValidate().validate(population=population)
    out = PositionValidate().validate(population=out, pool=p, posmap=pm)
    assert np.array_equal(out, np.array([valid]))


def test_duplicates_validate_matches_rowwise_unique_on_large_population():
    rng = np.random.default_rng(1)
    population = rng.integers(0, 40, size=(20000, 9))
    population = np.vstack((population, population[:5000, ::-1]))
    out = DuplicatesValidate().validate(population=population)

    s = np.sort(population, axis=1)
    keep = ~(s[:, 1:] == s[:, :-1]).any(axis=1)
    _, first = np.unique(s[keep], axis=0, return_index=True)
    expected = population[keep][np.sort(first)]
    assert np.array_equal(out, expected)


def test_first_unique_rows_falls_back_on_hash_collision(monkeypatch):
    import pangadfs.validate as v
    rows = np.sort(np.random.default_rng(2).integers(0, 30, size=(500, 3)), axis=1)
    # every row hashes to 0, forcing the exact fallback path
    monkeypatch.setattr(v, '_row_hash_weights', np.zeros(1024, dtype=np.uint64))
    idx = v._first_unique_rows(rows)
    _, expected = np.unique(rows, axis=0, return_index=True)
    assert np.array_equal(np.sort(idx), np.sort(expected))
