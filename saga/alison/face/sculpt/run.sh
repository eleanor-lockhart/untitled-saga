#!/bin/sh
cd /home/eleanor/untitled-saga; NUMBA_NUM_THREADS=10 exec systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 uv run python "$@"
