#!/bin/bash
# saga/kit/worker.sh FILM [W: 1920]      draws finished frames of every shot that has been handed over by   touch out/FILM/ready/ID   (touch it again after a change: it is drawn again).
# Start two, in the background, when the first shots are right; nobody has to wait for anybody then. It ends when out/FILM/STOP exists. What it did: out/FILM/done.txt; where every shot stands: desk.py FILM state
cd "$(dirname "$0")/../.." || exit 1; F=$(basename "$1"); W=${2:-1920}; O=out/$F; [ -d "saga/$F" ] || { echo "no film saga/$F"; exit 1; }; mkdir -p "$O/ready" "$O/done" "$O/busy"
while [ ! -e "$O/STOP" ]; do
  did=
  for f in $(ls -tr "$O/ready"); do
    c=$O/done/$f; [ -e "$c" ] && [ ! "$O/ready/$f" -nt "$c" ] && continue
    mkdir "$O/busy/$f" 2>/dev/null || continue
    touch "$c.start"; t=$(date +%s); saga/kit/gate.sh -big uv run python saga/kit/make.py "saga/$F" final "$f" "$W" 2 --force > "$c.log" 2>&1; r=$?
    touch -r "$c.start" "$c"; rmdir "$O/busy/$f"; echo "$(date +%H:%M:%S) $f $([ $r = 0 ] && echo ok || echo FAILED) $(( $(date +%s) - t )) s: $(tail -1 "$c.log" | cut -c1-160)" >> "$O/done.txt"; did=1; break
  done
  [ -z "$did" ] && sleep 8
done
