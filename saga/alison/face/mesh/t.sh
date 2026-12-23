#!/bin/sh
# one render at a time, under the cap
cd /home/eleanor/untitled-saga; NUMBA_NUM_THREADS=10 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 uv run python "$@"
