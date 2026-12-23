# For whoever builds in this film

First `saga/kit/BRIEF.md`: all of it holds, and above all its seven questions. Here is only what is different in this film.

## Draft 2 (23 December, daytime; this part is right wherever it disagrees with the rest)

Ellie has seen draft 1 and likes it; she wants another full pass. **Read `PAGE2.md` whole, your shots twice; the new `clock.py`; the docstrings of the shared parts your shots use** (`common/navy.py`, `common/boom.py`, `common/plate5.py`; all three are ready), and what the second critic wrote about your shots (`grep` their ids in `out/dock/review/fable/2_critique.md` and `1_cold.md`). `PAGE.md` you know.

**The clock today, local time.** Blocks of ALL your shots by about **12:40**, crude but moving. Notes come while you work. **At 14:00 what is there gets rendered.** Ellie is awake and at this machine: the gate matters more than ever.

**What is not in your message does not change by one pixel.** If you touch shared code (`act5`, `faces5`, `crew5`, `bridge5`, `admiral5`, `station`, `sickle`, `beads`, `sign`, `whiteline`), add a parameter whose default is the old picture. Nobody edits `navy.py`, `boom.py` or `plate5.py` but the director: say what you miss, or wrap it in your own folder.

**A shot that changes** may keep all of its old code: change what the page names, and protect the rest. The pictures of draft 1 are in `out/dock/draft1/frames/ID/`. **A new shot** is a function with its new name in your own `film.py`. If a shot has come to you from another folder, copy what you need out of that folder's `film.py`; do not edit there.

**Explosions, white light, glare: measure the flashing** on every frame (`block ID 640 1`, limit 25 %).

**Your last message** today: at most 150 words.

## Everything else

**Read, in this order:** `saga/kit/BRIEF.md`; `saga/STYLE.md`; this film's `WORDS.md` (Ellie's; private); its `PAGE.md`, all of it once, your shots twice; its `clock.py`. Then only the code your message names. Reading is at most a quarter of an hour.

**The clock tonight (22 December, local time).** Blocks of ALL your shots by about **23:15**: crude but moving, right framing, right change of light. Then you go on by yourself, the weakest first, and block again after every real improvement. Notes from the director come while you work. **At 01:00 what is there gets rendered,** so at any moment what is in your folder must run. If you change something in a shot that is already good, keep the good one until the new one is better.

**The gate.** Ellie's desktop was once taken down by our jobs. Everything heavier than reading a file goes through `out/dock/slot`:

    out/dock/slot uv run python saga/kit/make.py saga/dock block K1 480 2          # crude and moving; 640 1 later, to measure flashing
    out/dock/slot uv run python saga/kit/make.py saga/dock strip K1                # what the shot says
    out/dock/slot uv run python saga/kit/make.py saga/dock run K1 ...              # how an event moves
    out/dock/slot uv run python saga/kit/make.py saga/dock still K1 2.4 1280       # one frame
    out/dock/slot .venv/bin/python my_own_test.py

It waits for a free place (six on the whole machine), then runs with 4 threads and 3 GB. **One job at a time each.** Never two in the background, never around the gate, never with more threads. No `pkill`, no `pgrep` loops; stop only what you started, by its pid. A shot at 1920 should cost less than 10 seconds a frame with 8 threads; tell me if one does not.

**Folders.** Yours is `saga/dock/<yours>/`, your shots are functions in its `film.py`. Shared parts go into `saga/dock/common/` under the name the page gives, with a docstring that says how to use them, and an empty file `NAME_READY` beside them as soon as others can use them, however crude; keep the interface after that. Test pictures: `out/dock/wip/<yours>/` only. Every `film.py` begins with `import crimson` and, for parts of the earlier films, `import old; old.use('alison/common', ...)` (read `common/old.py`: it says why). Copy from an old `film.py`, never import it. Change nothing in `saga/alison`, `saga/shift`, `saga/kit` or `saga/*.py`.

**Stand-ins.** If a shared part is not ready, use a crude stand-in of your own and swap it later. Do not wait.

**Clarity first.** The one complaint about the last film was that a scene could be followed only by somebody who knew the script. So: where are we, who is it, what do they do, why. Squint at 160 pixels. Big shapes. Her favourite pictures are always the same kind: *a coloured sky, a dark shape and one kept lamp.*

**Beauty second, and it matters.** This is an engraving. Lines follow the form; at least three steps on whatever is lit; blacks are large. If a shot is right and dull, change the camera, not the detail.

**No:** image generators, downloads, web, commits, pushes, changes to settings. The story goes nowhere outside this machine. No guessing in comments about what was found underground.

**Your last message:** at most 200 words: each shot, what works, what is weakest, seconds a frame at 1920, flashing on every frame (limit 25%), what others can import, what you did not check.
