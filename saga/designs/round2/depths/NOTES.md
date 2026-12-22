# One ringed way at three depths, and the fall through them

Output: `out/designs2/depths_1..4.mp4` (1280 x 720, 24 fps, silent) and `.png` (1920 x 1080, one frame of each). From the repo root, with N one of 1 2 3 4:

    uv run python saga/designs/round2/depths/depths.py N still          # the picture
    uv run python saga/designs/round2/depths/depths.py N loop 20        # the film, at that crf; prints how it closes
    uv run python saga/designs/round2/depths/depths.py N look 44 1280   # frame 44, and the same at 200 px, in out/designs2/wip/depths
    uv run python saga/designs/round2/depths/depths.py N strip 0 16 24 320   # twenty-four frames, sixteen apart (width a multiple of 16)
    uv run python saga/designs/round2/depths/sheet.py 640 1:40 4:206        # any frames side by side
    uv run python saga/designs/round2/depths/flash.py 1 2 3 4           # flashing in the finished films

| | the idea | what is weakest |
|---|---|---|
| 1 | pale worn rings, one after another, going down round a bend into indigo; a tug at work | only the tug says how large it is; without it this could be the inside of a turned pot, or a record |
| 2 | violet; the rings have lost their common middle, every third carries a row of upright shapes and turns against the next | the one with the least of its own; the rows can be read as the teeth of a gear, and pink lines come in on the near right before the middle has earned them |
| 3 | red bands on black round a flat black disc with a thin burning edge; the patch of lamplight moves first and the lamp follows | red here is a pink, so it can look like neon; a cold reader took the light that moves first for a fault when shown it in a still, so the picture shows them together |
| 4 | one shot, 17.5 s: a lamp comes on in the dark, the rings go by from pale to violet to red, the black disc opens over everything, the lamp goes out | the tug hangs still and only the place moves; for two seconds blue and white edges come through between violet and red, which is a pleasure and also muddies the order |

- `well.py` is the place. A ring is a plate with a hole in it, met exactly by each ray, so there is no marching: under half a second a frame. **One number, the depth, decides a ring's colour, wear, fit, and the cut of the blocks standing on it.**
  Looking further in is looking deeper, so the next colour is always already there in the middle.
- `depths.py` is the shots. `place(d)` holds everything that differs between depths; the fall is the same function with `d` moving. `craft.py` draws the ship (`../field/tug.py` with one load) and its lamp.
- Light changes sides on the way: near the edge it falls on the faces turned to us, deep in it comes from the middle and those faces are black.
- A colour changes from the core of each engraved line outward (`cut`), so no ring ever jumps from one register to another.
- Lines widen where the wall moves fast on the page (`P` in `look`), so they do not strobe.
- In the fall a ring also reddens a little while it comes toward us (`DEEP` runs ahead of `WENT`): nineteen rings pass, and true distance would ask for forty-two.
- A loop closes because six rings pass in it and the six are always the same six.
- Numba (0.68) miscompiled a small loop over the line layers in `cut` and gave colours outside the sixteen; `ruled` is written out four times for that reason. If colours look too bright, count the registers.
- **Speed closes the lines** (`calm` in `fall`, `B` in `cut`). The first version of the fall flashed: 43% of one patch changed more than three times a second, because each near ring carried five or six bright lines past dark ones. Slowing it down
  did nothing (44, 47, 51% at 2.1, 1.5 and 1.2 rings a second). Letting lines close into flat bands where the wall rushes past took it to 7% at full speed, and looks better: fast things are cut paper, slow things are engraved.
  `flash.py` here averages over big blocks and missed it; use `saga/flash.py`.
