# Untitled Saga: the engraved Hex

Version 0.2, from two films: *Found* (`demos/found.mp4`, 32 seconds) and a second of 4 minutes 20 in 73 cuts that is not public yet. Everything in `styles/hex/STYLE.md` and `styles/hex/kaledathela/` still holds unless this page says otherwise; `REVIEW.md` says why it does. How a film is *run* is `MAKING.md`.

**In a sentence:** gothic wood engraving in sixteen colours, lit by one lamp, cut like a film, with nobody explaining anything.

## The surface

1. **A gradation is a line.** Between two neighbouring registers the lighter is cut as lines that swell with the light. A point is one register or the other; only a line's edge is smoothed. (`burin.engrave`)
2. **The line belongs to the form.** Skin is cut across the head, cloth round the body, the ground in rings about the lamp, a trunk up its length. Lines are fixed to the thing, so they do not crawl; when they would crowd with distance every second one dies away.
   **One exception:** a line that moves by about half its own spacing a frame buzzes (a fast travel over a ruled plane, a shaft swung by its lamp). There the ruling stands still on the page and the thing moves under it. (`buzz.py`)
3. **The last step belongs to the light.** A thing is lit in its own registers and only its brightest step takes the light's: F by a kept lamp, A by a searchlight. So the frame always says whose light you are standing in.
4. **Her eyes are her own.** Register 7 whoever is lighting her, and in the dark they are what is left.
5. **Few shapes, large.** Squint: one dark mass, one light one, and a face or a lamp where they meet. (`kit/make.py FILM strip` prints the squint under every frame.)
6. **No text.** The only signature is the strip of sixteen, after the story is over.
7. **Whatever is lit has three steps at least.** One flat bright area is a hole in the picture, and a spot of light with nothing in it is a disc. Light lies *on* something: show that surface's relief, with no more than half of the spot in the lamp's own register. Broad ground or water beside a lamp keeps its own registers (`OWN` = 1, or `K` = -1).
8. **Black has a measure** (`strip` prints it: the share of the frame in registers 0 and 1, more or less). A close-up is about 60 per cent black; over 90 it loses its face. A wide can take far more. Whoever is dark on dark has one hard edge of light on the side that faces the lamp.
9. **Far things may stay vague.** They were praised for it, twice.

## The staging

10. **Every beat is something happening to a light**, and it happens where the eye already is.
11. **Wide for the world, close for the will.** Decisions are in the eyes: a look takes four frames, then holds.
12. **Close shots do not move.** The camera travels in the wides, on ones, slowly. Figures change on twos.
13. **The Pastor's things are sustained, straight and white; hers strike, and stop.** In sound as well. **He steals from churches:** his halo is a searchlight, and his cross is register D.
14. **If one thing does something to another, something is seen going across.** In one colour, tied at both ends while it lasts (a line with two free ends is a shot), and it begins while the cause is still moving. Two things that happen one after the other are a coincidence. *Three strangers charted a shot correctly to
    the frame and could not say why it happened; when the light was drawn out of the one and into the other as threads, the next one said so unasked.*
15. **The cause comes first in the order of the shots.** The same two shots the other way round told the opposite story.
16. **A light shows where it comes from.** A hunting beam has its source in the picture at least once, narrow there and wide where it lands. A lamp is a drum with a beam leaving it: seen from the front, a white disc in a ring is a porthole.
17. **A touch is a shadow closing on a hand.** Without the shadow two strangers saw a wave.
18. **Speed needs a slow half.** Whatever will be hit stands in plain sight for eight frames first. One big clear shape on a plain ground, a hold after, and a camera that is late. What was torn loose flies on.
19. **A steady stream is a ruled fan with a white root; only a burst is particles** (`sparks.py`). Thick bright rays that sweep flash as badly as a storm of sparks: rule them finer than 12 pixels apart at 1920.
20. **A flash-cut is one noun.** Something in the present sets it off, and the face we come back to has changed. The same picture returns with more in it. Memory has registers of its own and none of the present's violet, so that one frame is enough to know where we are. It is heard a few frames before it is seen.
21. **One person, one outline, one colour,** and nobody else has either. What has happened to a thing (an arm gone, a lamp out) belongs to its model, and is still there in the next shot.
22. **A mask acts with one lit eye.** With both lenses dark it is an object. The inside of the lens stays in shadow; the white of the eye is the brightest thing in there; half-shut lids look sly.

## The tools

| | |
|---|---|
| `kit/` | how a film is made: the clock, blocks, the cut, checks, strangers, the screening page. `kit/make.py --help`; `kit/example` is a small film that uses all of it |
| `kit/scene.py` | **begin here:** the smallest scene, one thing and one lamp, with every number explained |
| `burin.py` | distance-field vocabulary, the camera's pass, the printer's pass, a beam seen from the side |
| `sky.py` | the Primary, the Worm-border, stars, haze: by direction, so it is one sky for every shot |
| `coven.py` | the witch, her hand, the lantern, the nave of ribs, the waste; `pose(...)` is every number that moves. `press.py`: `shot(cam, pose, lights, ...)`, one frame of her world |
| `hand.py` | one human hand, jointed, bare or wrapped, left or right, near enough to fill the frame: `pose(...)`, nine holds, `reach` to a point |
| `sparks.py` | bursts that fly, fall, bounce off planes and say where their light is |
| `flash.py`, `buzz.py` | what stills cannot show: a film that flashes, and lines that swap places. `kit/make.py FILM check` runs both on the finished cut, every frame of it |
| `board.py` | a place drawn from above (`overhead`); a light animatic for films made with `coven.py` (`rough`) |
| `film_found.py`, `score_found.py`, `render.sh` | *Found*, which is older than the kit: `saga/render.sh film_found.py [--small]` |
| `plates_witch.py`, `plate_pastor.py`; `designs/` | the plates; the two rounds of design, with their notes: a tug, a field of cargo, tunnels, a masked person, cloth that hangs (`designs/round2/anarchist/cloth.py`) |

There is no water with waves, and no walking person. It runs on the CPU. A distance field that is walked past is what costs: give everything a bounding volume, and solve level ground.

## Not solved

- Nobody has walked near the camera, spoken with a face, or been hit. Two steps in silhouette is all. A rig is the next study, then `COMBAT.md` on this surface.
- The witch still sits, and her eyes, lids, head and body have only ever moved together. The masked face has been moved part by part (eyes, lids, head, hands), and it works; `FIELD.md` has the table for her.
- White is the searchlight's colour (rule 3) and also the stars'. Decide on the page which of them owns A in this film.
- Hair is carved, and does not blow.
- **Pace.** No number and no stranger can judge it. Only Ellie has.
- **Sound.** Everything is measured and nobody who makes it has heard it.

---
*Changes.* 0.2 (22 December 2026): rules 7 to 9 and 14 to 22, from the second film; old rules 7 to 11 are 10 to 13 now. The hand has been seen near and holds. 0.1 (21 December): from *Found* and three plates.
