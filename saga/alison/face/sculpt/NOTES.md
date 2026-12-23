# The sculpted head (22 December 2026). PRIVATE

One signed distance field, two women. Nothing is loaded, everything is code.
The young woman's look began in two generated pictures that Ellie chose (`out/wall/08-alison_p03.jpg`, `_p04.jpg`). They were looked at, not traced or loaded.

## Run it (from the repository root)
| | |
|---|---|
| `saga/alison/face/sculpt/run.sh saga/alison/face/sculpt/face.py young 640 final` | `six_young.png` (or `older`). Without `final`: `wip_young.png`. With `grey`: tone only |
| `... face.py young film` | `turn_young.mp4`. `film 6`: every sixth frame, and a strip of twelve |
| `... look.py [close]` | both heads bald, in plain grey: front, three-quarter, profile |
| `... shuffle.py FOLDER` | the six faces in another order at 320 wide, for a cold reader |

`run.sh` holds the memory cap and ten threads.

## Call it
```python
from face import picture, REST, SIX; from facesdf import pose
img = picture(pose('young', yaw=20, pitch=4, look=(0, 1300, 0), up=(.9, .9), cz=(.6, .6)), 1280, 720, 'young', cam=camera(0, 0, 1300, (0, 0, -8), 90))
```
Millimetres. x is the picture's right, y is toward us, z is up; the pupils are at z = 0. A pair is (left, right of the picture); one number means both.

| number | |
|---|---|
| `yaw pitch roll` | the head on its neck, degrees; the body stays |
| `look` | the point the eyes are on, in body space, whatever the head does. The upper lid follows it |
| `up` / `low` | upper lid, 0 shut, 1 open, 1.3 afraid / lower lid raised |
| `bin` `bout` `knit` | inner brow, outer brow, brows together |
| `cheek` `cx` `cz` | cheek up, mouth corner outward, mouth corner up |
| `apart` `jaw` `press` | lips apart, jaw, lips pressed thin |
| `dull` | empty eyes: at .5 the glint is gone, at 1 the pupils are wide |
| `lift` | her hair rises, for weightlessness. Written, not tested |

A person is a dictionary (`YOUNG`, `OLDER`) and two measured curves: the midline profile, and the half width at each height. A third person is a third dictionary, plus registers in `LOOK` and a lamp in `key`.

## How it is made
1. `facesdf.head`: a brain case and a face lofted from the two curves; then brow bone, sockets, cheeks, nose, lips, ear, eyeballs, lids.
2. `facesdf.warp`: an expression moves space first and the form is asked for afterwards, so skin, lips and brows go together. The mouth opens as a gap in that space, with teeth and dark behind it.
3. `look.trace`: skin is lit from a slope taken over 10 mm mixed with the true one. That was the largest single gain: it took out the lumps and the wedge on the nose.
4. `face.picture`: registers and lines. Eyes, teeth and lashes are flat, never hatched. Make-up (`soot`) and the older woman's lines (`years`) are drawn in the head's own coordinates.

## What was learned
- Age came from proportion, eye size and contrast. Lines beside the mouth cost the older woman ten years at once: use them at a third of what looks right in close-up.
- Brown is lines of register 2 left standing in E. Plain E is orange.
- Sly came from one corner higher, narrowed lids and a turned head. Empty is level lids, both corners alike, no glint.
- A mouth that bends by a parabola makes a V. It needs a flatter middle.

## What it cannot do
- Speak: no mouth shapes for sounds, no tongue, no lower teeth. `jaw` beyond about .4 is untested.
- Be seen from behind or from far below; only 0 to 35 degrees of yaw have been looked at in the finished picture, and profile only in grey.
- Blow or swing the hair; it is one solid. Crimson is register D, which is nearer pink.
- The body is a neck, shoulders and a collar.
