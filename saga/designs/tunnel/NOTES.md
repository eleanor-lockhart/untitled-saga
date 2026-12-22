# What is it like in there? Four subspace tunnels

Output: `out/designs/tunnel_1..4.png` (1920 x 1080, one frame of the loop) and `.mp4` (1280 x 720, 24 fps, seamless, silent).
From the repo root, with `F` one of the files below:

    uv run python saga/designs/tunnel/F.py still            # the poster frame
    uv run python saga/designs/tunnel/F.py loop 20          # the loop, at that crf; prints size, seam and flicker
    uv run python saga/designs/tunnel/F.py look 40 1920     # frame 40, and the same at 200 px (TUN_TMP says where)
    uv run python saga/designs/tunnel/F.py strip 0 16 12    # twelve frames, sixteen apart

| | file | the idea | what is weakest |
|---|---|---|---|
| 1 | `gullet.py` | a ringed throat passes the ship along: a squeeze comes through the rings toward us | the blue seams are neon: nearest of the four to a theme-park tunnel, and the still does not show the squeeze |
| 2 | `rose.py` | tiers of hooded, ringed things, ring against ring, all facing a black disc with a burning edge | the disc is a black hole to anybody who has seen a film; the forms are only angels, or grubs, close up |
| 3 | `dropoff.py` | a ruled sea overhead, a wall going down for ever, and a length of something passing far below | least like hyperspace; the thing below can be read as a pipe until it moves |
| 4 | `warp.py` | two ruled ring-systems beat against each other while the registers cycle | the least made and the least deep: a pattern before it is a place. The ship is easily lost in it |

`flash.py 1 2 3 4` counts changes of brightness in the finished loops. `kit.py` has what they share: the ship (one distance field in metres, 112 long), its lamp and beam, `cut` (burin.engrave with a
pitch per point) and the loop. `ship_sheet.py` draws the ship from several sides. `crop.py` is for looking closely.

- A loop closes because every motion is a sine of the phase or a whole number of rings, forms or cycles.
- In 2 the pattern grows by one repeat a loop, so the ship falls for ever and the disc gets no nearer.
- In 4 the cycle is eighteen steps of fifteen registers, ordered by brightness so that nothing flashes. F is left out: it is the lamp's.
- The ship is drawn to be seen: its scale against the walls is a decision for each picture, not a measurement.
