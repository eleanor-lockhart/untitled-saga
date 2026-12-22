#!/bin/sh
# every sheet; pass --small for half size into out/designs/wip
cd "$(dirname "$0")/../../.." && for n in one two three four; do uv run python saga/designs/pilot/$n.py "$@" || exit 1; done
