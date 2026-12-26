#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E3b entry: stronger-stimulus replication with a configurable stimulus-pool size.

Thin wrapper around the unchanged dynamics_e3 pipeline. Exposes --stim-top-n, mutates
the module-level dsr.P_ST in place, strips the flag, then calls dynamics_e3.main().
"""
import sys

import dynamics_stim_response as dsr
import dynamics_e3 as e3


def _take_value(flag, default, cast=str):
    if flag not in sys.argv:
        return default
    i = sys.argv.index(flag)
    if i + 1 >= len(sys.argv):
        raise SystemExit(f'{flag} requires a value')
    value = cast(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    return value


def main():
    top_n = _take_value('--stim-top-n', 100, int)
    dsr.P_ST['stim_pool']['top_n'] = top_n
    e3.main()


if __name__ == '__main__':
    main()
