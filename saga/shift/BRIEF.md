# For everybody who builds a shot

Draft 2 of a four-and-a-half-minute engraved film, today. Ellie, whose film it is, has seen draft 1, likes it a great deal, and has asked for a full revision; she is awake and waiting for it. The director (Claude, the agent that sent you) cuts it together as pieces arrive and sends notes while you work.

**Read, in this order:** `saga/STYLE.md`; the end of `saga/story/the-shift.local.md` (her words on draft 1); `saga/shift/PAGE.md`, all of it, twice where your own shots are; `saga/shift/common/clock.py`, `props.py`, `tools.py`; the docstring of `saga/shift/render.py`. Look at `out/shift/cuts/shift-draft-1.mp4` as frames where your shots touch it. Then only the code your own brief names.

## The order of work

1. **Block all your shots first.** Crude but moving: right framing, right screen side, right change of light, at the right second. Half an hour at most for all of them together. As soon as one moves: `NUMBA_NUM_THREADS=4 uv run python saga/shift/render.py block <ID> 480 2`. The director watches `out/shift/block/`.
   Do not polish one shot while another has no block. Nobody waits for anybody: where you need something another builder is still making, use a stand-in and swap it later.
2. **Then finish them, weakest first.** Block again (`640 2`) after each real improvement, so that the film in the director's hands is always the best there is.
3. **Then measure:** `NUMBA_NUM_THREADS=8 uv run python saga/shift/render.py time <ID> 1280`. The aim is 2 to 4 seconds a frame at 1280 with 8 threads. Eight is the limit. (Very short shots may cost more.)

A shot is drawn whole, from its own second 0. The film uses pieces of it: `python3 saga/shift/common/clock.py` prints which. Work on the piece that is used; the rest only has to exist.

## How to look

Read every picture you make. `strip` for what the shot says; `run` at every event, for how it moves. For each shot, before you call it good, write down what a stranger who has read nothing would say is happening at its beginning, middle and end, and compare that with its line in `clock.py`.
"Looks right" is not an answer. Answer with: the frame where the event happens; how much of the middle frame is black; the flash check (`block <ID> 480 1`, then `uv run python saga/flash.py out/shift/block/<ID>.mp4`); for anything ruled that moves, the buzz check (`saga/buzz.py`); seconds a frame.
Name one fault a round and fix that. What usually goes wrong here: too much ink, too many small things, a thing nobody could name, a figure that is a black lump, an eye that points at nothing, hands like mittens, everything happening at one speed.

**Fast shots.** Draft 1 was slow on purpose; the chase and the crash are not. What makes speed readable: one big clear shape against a plain ground; a held beat just before and just after; the thing that is hit is seen *before* it is hit, for at least eight frames; the camera is late, not early; things that weigh something keep going after the thing that carried them stops. Look at them at the speed they run (`block`, then read six consecutive frames), never only as stills.
**Flash shots.** One noun. Look at the middle frame of the used piece at 320 wide and say what it is in five words. If you need a sixth, simplify.

## Rules

- Work only in your own folder, `saga/shift/<folder>/`. Shots are functions in its `film.py`. Test pictures go to `out/shift/wip/`. Do not change anybody else's files, nor anything in `saga/` outside `saga/shift/`: import it, or copy it into your folder and change the copy. One exception: a line of `CUES` for one of your own shots, with a single small edit, reported.
- A module that somebody else will import needs a name of its own (every folder has a `film.py`, so `film` cannot be imported across folders; and never `site`, `cloth`, `figure`, `garments`, `pilot_body`). Never load a `film.py` under an invented module name: it spoils numba's cache.
- **Do not change a shot that is finished** (everything the page does not list as new or done again). If you touch a module such a shot uses, add a parameter whose default is the old behaviour, and render one old still before and after to show that it has not moved.
- A frame depends on `t` alone. Set-up that takes longer than ten seconds (cloth) is worked out once, cached in your folder's `cache/`, keyed by what went into it. `uv run python saga/shift/<folder>/film.py bake` must fill the cache.
- Sizes are fractions of W and H. Engraved lines are about 6.5 px apart at 1080 lines, 4.3 at 720; at 480 wide they may close up into tone, which is fine. Check one still at 1920 before you finish: that is the size it is delivered at.
- The machine: 32 threads and 31 GB shared by nine builders. `NUMBA_NUM_THREADS=4` for tests, at most two processes at a time, no process over 2 GB. Stop only processes you started, by pid. The graphics card does not work; do not try it.
- **No image generator, no downloads, no installs, no web.** Do not open any picture under `saga/boards/*/gen/`. Everything on screen is made here, in code.
- The story is private. Nothing from `saga/shift/` is copied anywhere else. Do not commit; the director does.
- Do not ask questions. Decide, note it, go on.

## Your last message

At most 200 words: for each shot, what works, what is weakest, seconds a frame, the black, the flash, any cue you moved; and what other builders can import from you.
