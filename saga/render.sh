#!/bin/sh
# render a film in N processes: saga/render.sh film_found.py [--small ...]
f=$1; shift; n=${N:-6}; uv run python saga/$f --small --still 0 >/dev/null
i=0; while [ $i -lt $n ]; do uv run python saga/$f --part $i/$n "$@" > out/render_$i.log 2>&1 & i=$((i+1)); done; wait; tail -qn1 out/render_*.log
