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
