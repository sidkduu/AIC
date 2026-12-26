#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E2b entry: stronger-stimulus confirmation.

Thin wrapper around the unchanged dynamics_stim_response pipeline. It exposes
--stim-top-n and --r-stim-grid, mutates the module-level P_ST in place, strips those
flags, then calls the original main(). Existing E2/E3 code is not modified.
"""
import sys

import dynamics_stim_response as dsr


def _take_value(flag, default, cast=str):
    if flag not in sys.argv:
        return default
    i = sys.argv.index(flag)
    if i + 1 >= len(sys.argv):
        raise SystemExit(f'{flag} requires a value')
    value = cast(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    return value


def _take_grid(flag, default):
    if flag not in sys.argv:
        return default
    i = sys.argv.index(flag)
    vals = []
    j = i + 1
    while j < len(sys.argv) and not sys.argv[j].startswith('--'):
        vals.append(float(sys.argv[j]))
        j += 1
    del sys.argv[i:j]
    if not vals:
        raise SystemExit(f'{flag} requires at least one value')
    return tuple(vals)


def main():
    top_n = _take_value('--stim-top-n', 292, int)
    grid = _take_grid('--r-stim-grid', (100.0, 200.0, 400.0))
    dsr.P_ST['stim_pool']['top_n'] = top_n
    dsr.P_ST['r_stim_grid'] = grid
    dsr.main()


if __name__ == '__main__':
    main()
