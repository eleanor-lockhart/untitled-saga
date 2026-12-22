#!/bin/sh
# every plate at once, then the sheet: go.sh --small "1 2 3 4"
cd "$(dirname "$0")/../../.."; for i in ${2:-1 2 3 4}; do uv run python saga/designs/yard/plates.py $i $1 & done; wait; uv run python saga/designs/yard/look.py $1
