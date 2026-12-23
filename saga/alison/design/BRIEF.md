# Design round 1 of the third film (22 December 2026). PRIVATE

Three boards for Ellie to mark: Alison, a crewmate, the freighter *Aurora Sunset*. Read, in order: `../WORDS.md` (hers, highest authority), `saga/STYLE.md`, `saga/TASTE.md` (top part), `saga/kit/BRIEF.md`, `saga/kit/scene.py`.
Your useful starting code: `saga/designs/round2/anarchist/` (figure.py, garments.py, cloth.py, people.py, NOTES.md) for people; `saga/designs/` and `saga/designs/round2/field` for ships.

## What is wanted

Pictures in OUR style, in code, 1920 x 1080 PNG, that answer the board's question in different ways. Each one commits to a different idea. Not finished art: a stranger at 200 pixels wide must know what it is. She picks things to which something has HAPPENED (a mended brow, a ring come loose), real equipment and not costume.
Everybody in this film but the rim people is from the crowded middle of this universe: sleek, iconic, exaggerated, a touch of goth and alternative, sincere about it. Not the patched work clothes of the last film.

**Alison.** About 19, an adult; a killer for hire playing a crew member. Bright red hair, green-hazel eyes, bare face indoors. Edgy and sincere; "almost Hot Topic goth (don't overindex on this, just as a data point)". Bare midriff, badass heels are in her words; the heels are magnetic, because the ship is weightless: they are how she stands anywhere. She is dangerous and not on display: she looks at us, poses are for work.
What is hidden: she is sociopathic, dependent on an inhaler (seradrin), and can move small things without touching them.
**Colour problem, for you to solve in different ways:** greens (4 to 7) belong to the witch. D is alarm and the Pastor. Hair could be D cut with E, or E with D shadows. Eyes could be one single point of 6 used nowhere else, or 8 and F (hazel). Say in NOTES which you did.
**The crewmate.** They will matter moderately: "Make them intresting/distinctive so that the audience (and us!) may wonder what's up and learn more". The warmest person aboard. One outline and one colour nobody else has (not orange sleeve, not slate cap, not black hat). Something about them is unexplained and visible.
**The freighter.** Coasts without engines; crew weightless; must turn round and fire its engine to slow. In a subspace tunnel. The name is a colour: an aurora, a sunset. From the busy middle of the universe, so prouder than the yard's tugs; not sleek like Starfleet. Hull, engine and where people live must be readable from outside.

## Rules

Work in your own folder here. Pictures to `out/alison/design/`. NOTES.md: for each picture one line on the idea, one on its weakest point, the command. No generators, no web, no commits, no edits elsewhere. Do not open `saga/boards/*/gen/`.
**This desktop was brought down today by too many processes.** Every render: `NUMBA_NUM_THREADS=8 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 uv run python ...`, one at a time per builder. About 50 minutes. Last message at most 150 words: files, idea and weakest point of each.
