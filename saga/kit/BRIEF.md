# For whoever builds a shot

You have been given a place, a person or a thing, a folder of your own, and all the shots that belong to it. The director (the agent who sent you) cuts them together as they arrive and sends you notes while you work. This page is the same for every film. The film's own page is `PAGE.md` in its folder.

**Read, in this order:** `saga/STYLE.md`. The film's `WORDS.md` (what Ellie said; where anything disagrees with it, she is right). The film's `PAGE.md`, all of it, and twice where your shots are. Its `clock.py`. `uv run python saga/kit/make.py --help`. Then only the code your message names.

## The order of work

1. **Block all your shots first.** Crude, but moving: the right framing, the right side of the screen, the right change of light, at the right second. Half an hour for all of them together. As soon as one moves: `NUMBA_NUM_THREADS=4 uv run python saga/kit/make.py FILM block A 480 2`.
   Do not polish one shot while another has no block. Do not wait for anybody: use a stand-in, and swap it later. If others need something of yours, make that first, and say so with an empty file `..._READY`.
2. **Then finish them, the weakest first.** Block again (`640 2`) after every real improvement, so that the film in the director's hands is always the best there is.
3. **Then measure:** `block A 640 1` (flashing), `time A 1280`, one `still` at 1920.

A shot is drawn whole, from its own second 0. The film uses pieces of it (`make.py FILM cut`): work on what is used.

## Seven questions before you show a block

They come from 155 corrections that a director had to send on one film. The first two were more than half of them. `strip` helps with the first: under each frame it puts the same frame 160 pixels wide in three values.

1. **Can it be seen?** (52 of 155.) Cover the big frames and look only at the small ones. Who is it? What happens? If you cannot say, nobody will see it.
   A dark figure on a dark ground needs a hard edge of light on the side that faces the lamp. Somebody who acts is at least a fifth of the frame high. Nothing that is not the subject may be brighter than it. Fingers do not lie across the thing they are showing.
2. **Can one see why?** (34.) The cause comes before the effect, or stands beside it, and the effect begins *while the cause is still moving*. A light comes from something in the picture. A touch is a shadow closing on a hand. If one thing does something to another, something is seen going across, in one colour.
   A fast event has a slow half before it: whatever is hit has been in plain sight for at least eight frames. Then hold. And in every shot something *happens*.
3. **What else could it be?** (18.) Name three things it might be to somebody who has read nothing. We have made: a searchlight seen from the front (a porthole), a body of even rings (a vacuum hose), a ring of marks (a slice of kiwi), a filled wedge of sparks (a flag), a lit hem (a hook), two wreaths and a curve (a face), dust (stars),
   a device with a long barrel and a slot (a pistol), a seat with long bars (a gun; four hanging belts made it a seat), a thin white edge on an upper lip (a moustache, on a phone), a flask held at the hip (a guitar).
   The cure is nearly always unevenness, a side view, showing what it is attached to, or showing it once at work.
4. **Does it agree with the shots before and after?** (16.) Its brightness; how many of a thing there are; what is broken and what is still whole; which side of the screen; whose colour that is. Look at the neighbours' blocks: `make.py FILM sheet A B C`.
5. **Is the light modelled?** (11.) Never a flat flood. At least three steps on anything lit, and black folds in it. A spot of light is light *on a surface*, with the surface's relief in it, not a disc.
6. **What does the face say?** (9.) One word for each expression, a different word each time. Half-shut lids are sly. The white of the eye is the brightest thing in a lit face. The eyes look *at* something that is in the picture. Eyes first, then lids and brow, then the head, then the hands.
7. **Does it flash, shimmer or stick out?** (15.) Measure flashing only on every frame (`block A 640 1`): on every second frame a shower of sparks read 23% and was 54%. The limit is 25%. For anything ruled that moves: `saga/buzz.py`. Then the still at 1920, for gaps, specks and edges.

## How to look

Read every picture you make. `strip` is for what a shot says, `run` for how an event moves (always, for a fast one). Before you call a shot good, write down what a stranger would say happens at its beginning, middle and end, and compare that with its line in the clock.
"Looks right" is not an answer. Answer with the frame where it happens and with a number where there is one. Name one fault a round and mend that one. Too much ink, too many small things and everything at one speed are what goes wrong by itself.

- **A fast shot:** one big clear shape on a plain ground; a held beat before and after; the camera is late, never early; heavy things keep going when what carried them stops.
- **A flash of less than a second:** one noun. Look at its middle frame at 320 wide and say what it is in five words. If you need a sixth, simplify.
- **Something seen in many shots:** one model, with its *states* (whole, burnt, one arm gone) as numbers from the start.
- **Where one part sits on another** (a head on a body, a hand round a lamp): draw the joint once from the side, close, at 1920, and measure where each part has its zero. On film 4 every head stood 58 mm too far forward, in nine shots, and nobody saw it for a whole night, because each head was good and each body was good.
- **Nothing begins or ends in nothing.** Go through your shot once with this question only: a hand comes out of a sleeve, a flame out of a muzzle, a thing somebody shows out of a fist or a pocket (over about four drawings), a strap goes round and into the dark, and a face that something cuts off has that something lit. A thing without its other end was the commonest fault left at the end of film 4, and each took ten minutes. A hand that matters is a jointed one (`saga/hand.py`), never a sign for a hand.

## Rules

- Work only in your own folder. A shot is a function in its `film.py`. Test pictures go to `out/FILM/wip/`. What is not yours you import, or copy and change the copy. One exception: the cue of one of your own shots in `clock.py`, one small edit, reported.
- A module that others import needs a name of its own (every folder has a `film.py`). Never load a `film.py` under an invented name: it spoils numba's cache for everybody.
- **A shot that is finished does not change.** If you touch something it uses, add a parameter whose default is the old behaviour, and compare one still before and after.
- A frame depends on `t` alone. Whatever takes longer than ten seconds to set up is worked out once and kept in your folder's `cache/`.
- Sizes are fractions of W and H. Engraved lines are about 6.5 pixels apart at 1080 lines. The film is delivered at 1920.
- **The machine is shared.** `NUMBA_NUM_THREADS=4` for tests, two processes at a time, 2 GB each. Stop only what you started, by its pid.
  Ellie is using it too. Put a ceiling on anything heavy or new, so that a mistake kills your job and not her desktop: `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 COMMAND`.
- **No image generator, no download, no installation, no web.** Do not open anything under `saga/boards/*/gen/`. Everything on the screen is made here, in code. The witch is not redesigned.
- **The film is private.** Copy nothing out of its folder. Do not commit: the director does.
- Do not ask. Decide, write it down, go on.

## Your last message

At most 200 words. For each shot: what works, what is weakest, seconds a frame, how black, the flashing (on every frame), any cue you moved. And what others can import from you.
