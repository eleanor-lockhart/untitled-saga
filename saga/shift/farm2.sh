#!/bin/bash
# Renders what is on the list, in order, at the lowest priority, and keeps looking for more until out/shift/STOP exists.
# The list: out/shift/approved.txt, one shot a line: ID [width]. A line may be added while this runs. A shot is done again when its line gets a new number at the end (ID width 2).
cd /home/eleanor/untitled-saga; Q=$1; L=out/shift/approved_$Q.txt; D=out/shift/farm_done_$Q.txt; LOG=out/shift/farm_$Q.log; touch $L $D; J=${J:-4}; T=${T:-6}
while [ ! -e out/shift/STOP ]; do
  did=0
  while read -r id w n; do
    [ -z "$id" ] && continue; w=${w:-1280}; key="$id $w ${n:-1}"; grep -qxF "$key" $D && continue
    did=1; force=""; [ "${n:-1}" != 1 ] && [ ! -e "out/shift/.part_$id-$w-$n" ] && { rm -rf "out/shift/final/$w/$id"; touch "out/shift/.part_$id-$w-$n"; }
    s=$(date +%s); if nice -n 19 uv run python saga/shift/render.py final $id $w $J $T >> $LOG 2>&1; then echo "$key" >> $D; echo "RENDERED $id $w in $(( ($(date +%s) - s) / 60 )) min $(date +%H:%M)"; else echo "FAILED $id $w $(date +%H:%M): $(tail -1 $LOG | cut -c1-200)"; echo "$key" >> $D; fi
    break
  done < $L
  [ $did = 0 ] && sleep 20
done; echo "farm stopped"
