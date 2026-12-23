# The face study (22 December 2026). PRIVATE

The next film stands on bare human faces, close, that act without words. Ours are not good enough: `out/alison/design/alison_1.png` looks older than 19, sly instead of empty, a little like a clown. `crew_1.png` and `crew_2.png` were killed. This study makes a face module that works, before any shot.
Read: `saga/STYLE.md`, `saga/kit/BRIEF.md`, `saga/kit/scene.py`, `saga/FIELD.md` (the look table), the existing heads (`saga/alison/design/alison/ahead.py`, `saga/alison/design/crewmate/head.py`, `saga/coven.py`). `TIPS.md` here is written by a researcher while you work: read it after about 20 minutes and again near the end.

**Two people, one module.** (a) A woman of 19: red hair, pale, eyes hazel-green. Her look is not decided, so give her a plain bob cap and no scars. (b) A woman of about fifty, brown skin, white hair as one big simple cloud, who laughs easily. If the module can only make one of them it is not a module.

**What must be true**
1. A stranger says 19 for the one (say 17 to 23 is a pass) and about fifty for the other, and human for both.
2. Six faces of each, told apart at 320 pixels wide with one word each: at rest; a real smile (cheeks and lower lids); a polite smile that stops at the mouth, with eyes that are EMPTY and not sly; afraid; absent (drugged: unfocused, lids level); having just decided something.
3. Every part moves by its own number: gaze (at a point in the world), upper lid, lower lid, inner brow, outer brow, cheek, mouth corner, lips apart, jaw, head. All near symmetric at rest, a little uneven when they act.
4. One clip of each, 4 seconds at 24 fps, 640 wide, no cut: rest, eyes leave first, blink inside the turn, head follows, polite smile, smile goes and the eyes stay. (`FIELD.md`: eyes first.)
5. In our engraving: registers, ramps, lines round the form. Lines on a face are fine and quiet; big plain areas of light and dark carry it. No hatching over eyes or mouth.

**What makes a face young or old:** measure, do not guess. Young: eyes on the half line of the head or below, lower face short, fuller cheeks and a soft jaw, straight soft brow, short philtrum, small nose tip, no fold from nose to mouth, no lines beside the mouth. Older: the reverse, and then with affection.
Most common faults: eyes too wide open with white all round (startled), irises not touching the upper lid, corners of the mouth pulled too far, nose lit as a wedge, brows drawn as stickers, everything mirror symmetric.

**How to look:** contact sheet of six faces, at 960 and at 320 (squint). Then turn the picture upside down: what is wrong shows. Compare every round with the last one, side by side, and keep the better.

**Rules.** Work only in your folder. Output to `out/alison/face/<your folder>/`: `six_young.png`, `six_older.png`, `turn_young.mp4`, `turn_older.mp4`. No generators, no web, no downloads, no commits. Do not open `saga/boards/*/gen/`. The desktop went down today from too many processes: every render `NUMBA_NUM_THREADS=10 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 uv run python ...`, one at a time. About 90 minutes. NOTES.md: how it is made, how to call it, what it cannot do. Last message 200 words at most.

## Added 15:32: the young woman's look is decided
Ellie chose. **Look at** `out/wall/08-alison_p03.jpg` ("this is the best. this is exactly the imagination") and `08-alison_p04.jpg` ("very close to my imagination"). They are generated pictures: look and measure, never paste, trace or load them in code, and say in NOTES.md that the design began there. Open no other generated picture.
- **Hair:** crimson, a blunt choppy bob to the jaw with a ragged fringe over the forehead, one long lock in front at her left; no shaved side, no temple metal. Hair may stay simple in this study: a few big slabs and ragged ends. She will be weightless, so it must be able to lift.
- **Brows:** dark, straight, low, heavy. **Eyes:** long and level, upper lid cutting the iris, hazel-green and muted; black make-up smeared round them and run down in short streaks. **Mouth:** full, dark violet-brown, level corners. **Face:** long, strong jaw, high cheekbones. Two cuffs and two rings in her right ear.
- **At rest** she looks down on you a little, chin up, bored and level. That is the face the polite smile must come and go from.
- **Light:** warm from one side, big plain areas, fine lines round the form.
- She still has to be 19. The chosen picture could be 25: keep the bones and the make-up, and take the years off with fuller cheeks, smoother skin under the eyes and no line beside the mouth.
What you have already learned about the bare head stays good: finish the head first, then dress it.

## Added 15:42: the goal, in Ellie's words
"We are, after all, emulating PS1 era graphics - so what we want to go for is 'engaging', not necessarily photorealistic."
So: **few strong shapes, held with conviction.** When realism and a clear, appealing, readable face disagree, take the readable face. Planes may show. Simplify the nose, the ear and the skin before you simplify the eyes, brows and mouth: those carry the acting, and may be larger, darker and more graphic than life. Fewer lines on the skin. Acting may be posed and held, with quick changes between poses, and the tilt of the head does half of it. A stranger should want to know what she is thinking. Realistic and dull is a fail; stylised and alive is a pass. The six faces, the ages, the clip and the memory cap stand as written.
