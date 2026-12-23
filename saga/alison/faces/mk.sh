#!/bin/sh
cd /home/eleanor/untitled-saga; NUMBA_NUM_THREADS=4 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 uv run python saga/kit/make.py alison "$@"
