# The freighter, round 1

From the repo root, N = 1 2 3 (a width such as 1280 after it makes a test in `out/alison/design/wip_ship/`):

    NUMBA_NUM_THREADS=8 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 uv run python saga/alison/design/ship/plates.py N

| | the idea | weakest |
|---|---|---|
| 1 | *Sunset*, 190 m, coasting. The radiators are a half sun over the reactor, and under it a ladder of bars, as a sun lies on water. The crew live in a stepped tower lying on its side: when the engine burns, its foot is the floor. The lit line through the cargo is the tube from the crew to the engine | the sun can be read as a shell or a fan; the tower is close to a famous skyscraper |
| 2 | The same ship braking. It came out of the dark, nose first, turned over, and now burns ahead of itself; where it was is printed thin, in alternate lines. The sunset has gone to noon. One container came loose and has not slowed, so it is ahead of the ship | somebody who takes the two earlier ships for other ships will still say it flies away from its fire. The film can show it by motion; a still has to lean on the earlier ones |
| 3 | *Aurora*, another ship, about 95 m, in port. The radiator is a hanging fold along the whole ship, hottest at the hem, and the way to the engine is an open deck along its foot. Eight round windows, eight berths: one dark, somebody awake in another. A bay looks aft, over the deck, to the engine. A tug brings the last container up to its empty place | the house is a coffin, and nobody can miss it: too much, or just enough? The walker is right in scale, and so only 40 pixels high |

What has happened to them: one blade of the sun was split, laced, and never lit again; another is broken short. The aurora has a tear from top to bottom, laced with cable. In both, one berth of the eight is dark.

- Colour: the glow runs F, E, D, 3, 2, 1 outward. D is only the band between orange and violet, never a thing by itself. When the engine burns it is A, F, E and a trace of D. No greens.
- For the story: the open deck of 3 is a place from which somebody can fall into the tunnel. The tube of 1 has no such place yet.
- `hulls.py`: `sunset` and `aurora`, metres, x forward; `heat` is the glow. The cargo and the tug are `designs/round2/field`, the tunnel is `designs/round2/depths/well.py`, both imported and unchanged.
- Nobody but the maker has looked at these.
