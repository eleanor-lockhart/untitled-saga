# The crewmate, round 1

Run from the repository root, each with `NUMBA_NUM_THREADS=8 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 uv run python ...`. `--small` writes `wip_...` at half size. Pictures: `out/alison/design/`. Each takes under a minute.

| | the idea | its weakest point | command |
|---|---|---|---|
| crew_1 | She draws. About 60, wide, silver hair like a moon, stocking feet: the one aboard who does not wear magnets. Her sketches drift round her. One plate has its back painted out; she keeps it against herself, and its light gets out at the edges and on her throat. | The sketches are neat enough to be mistaken for signs. The held plate can be read as an ordinary tablet or a picture frame. | `saga/alison/design/crewmate/crew1.py` |
| crew_2 | Somebody's boots come too. About 25, tall and narrow, a plait that nothing holds down. The empty pair is in step beside him, tied to his belt; one strap of it is missing. He holds a hand down to them. | The one-sided smile, with half the face in shadow, is nearer sly than tender. The cord can be read as a dog's lead. | `saga/alison/design/crewmate/crew2.py` |

**Colours.** Crew 1 is lamp yellow (F): it is only ever the light of the drawings. Crew 2 is blue and cyan (B, C). Neither uses a green, and D is only on the lips.
**Skin** is cut in E by both, darker on her. It is the same register as the Anarchist's sleeve; only the sleeve is cloth.
**The face** is `head.py`, `face_pose(...)`: each lid, gaze, brow height and slope, smile, mouth open. It has been seen in a few expressions, as stills, and has not been moved.
**Not explained, on purpose:** what is on the plate; whose boots.
Not shown to a cold reader.
