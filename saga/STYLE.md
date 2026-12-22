# Untitled Saga: the engraved Hex

Version 0.1, from one film (`demos/found.mp4`) and three plates. Everything in `styles/hex/STYLE.md` and
`styles/hex/kaledathela/` still holds unless this page says otherwise; `REVIEW.md` says why it does.

**In a sentence:** gothic wood engraving in sixteen colours, lit by one lamp, cut like a film, with nobody explaining anything.

## The surface

1. **A gradation is a line.** Between two neighbouring registers the lighter is cut as lines that swell with the light. A
   point is one register or the other; only a line's edge is smoothed. (`burin.engrave`)
2. **The line belongs to the form.** Skin is cut across the head, cloth round the body, the ground in rings about the
   lamp, a trunk up its length. Lines are fixed to the thing, so they do not crawl; when they would crowd with distance
   every second one dies away. **One exception:** a line that moves by about half its own spacing a frame
   buzzes (a fast travel over a ruled plane, a shaft swung by its lamp). There the ruling stands still on the page and
   the thing moves under it. (`buzz.py`)
3. **The last step belongs to the light.** A thing is lit in its own registers and only its brightest step takes the
   light's: F by a kept lamp, A by a searchlight. So the frame always says whose light you are standing in.
4. **Her eyes are her own.** Register 7 whoever is lighting her, and in the dark they are what is left.
5. **Few shapes, large.** Squint: one dark mass, one light one, and a face or a lamp where they meet.
6. **No text.** The only signature is the strip of sixteen, after the story is over.

## The staging

7. **Every beat is something happening to a light**, and it happens where the eye already is.
8. **Wide for the world, close for the will.** Decisions are in the eyes: a look takes four frames, then holds.
9. **Close shots do not move.** The camera travels in the wides, on ones, slowly. Figures change on twos.
10. **The Pastor's things are sustained, straight and white; hers strike, and stop.** In sound as well.
11. **He steals from churches.** His halo is a searchlight. His cross is register D.

## The tools

| | |
|---|---|
| `burin.py` | distance-field vocabulary, the camera's pass, the printer's pass, a beam seen from the side |
| `sky.py` | the Primary, the Worm-border, stars, haze: by direction, so it is one sky for every shot |
| `coven.py` | the witch, her hand, the lantern, the nave of ribs, the waste; `pose(...)` is every number that moves |
| `board.py` | planning: the film moving in its own light with no line cut (`rough`), its colour strip, the plan from above, the page. See `STORYBOARD.md` |
| `press.py` | `shot(cam, pose, lights, ...)`: one frame |
| `flash.py`, `buzz.py` | what stills cannot show: a film that flashes, and lines that swap places. Run both on every cut, with every frame in it: a preview on every second frame hides flashing, and two shots that pass can fail across the cut between them |
| `film_found.py`, `score_found.py`, `render.sh` | *Found*: `saga/render.sh film_found.py [--small]` |
| `plates_witch.py`, `plate_pastor.py` | the plates |

It runs on the CPU. A distance field that is walked past is what costs: give everything a bounding volume, and solve level ground.

## Not solved

- She sits. Nobody has walked, spoken, or been hit. A rig is the next study, then `COMBAT.md` on this surface.
- The Pastor has his own scene file; he should move into a shared cast before he appears in a film.
- Hair and cloth are carved, and do not hang or blow.
- The hand is good as a silhouette and has not been seen near.
- White is the searchlight's colour (rule 3) and also the stars'. In *Found* its arrival is therefore not an event. Decide which of them owns A.
- Her eyes, lids, head and body have only ever moved together. `FIELD.md` has a table for moving them apart.
