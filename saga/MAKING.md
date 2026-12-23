# How we make a film

Version 2, 22 December 2026. Version 1 was a plan (`STORYBOARD.md`; read it with `git show 4122a82:saga/STORYBOARD.md`). This is what we really did for the second film, which is 4 minutes 20 seconds in 73 cuts, went from
the first design board to a second draft in 18 hours, and is not public yet. The mistakes are taken out and named. The evidence is entry 8 of `journal.md`. How a film should look is `STYLE.md`. What Ellie likes is `TASTE.md`.

## In short

1. **Ellie says what happens, and picks what things look like.** Nobody guesses either one.
2. **One page says what the film is. One clock says when.** Picture and sound both read the clock.
3. **Everybody blocks all their shots first,** crude and moving. The film is whole within the hour, and from then on it only gets better.
4. **Write down what you think it says. Then let a stranger read it.** What the stranger could not follow is what you mend.
5. **Measure what a still cannot show,** on every frame, on the finished cut.
6. **Ellie gets a whole film, on a page where she can mark it.** Her notes are about what it means. Do all of them.

Try it before you trust it: `uv run python saga/kit/make.py example block all 480 2`, then `... example join rough`. `make.py --help` lists the rest. The whole kit is in `saga/kit/`, with a film of two shots that uses all of it.

## Who does what

| | |
|---|---|
| **Ellie** | The story, in her words. What people and things look like, by marking pictures. Notes on every draft. What is public, and when. She is the only one who can say whether it is good, and whether it drags. |
| **The director**, the agent she talks to | Asks her. Writes the page and the clock. Sends builders out, looks at every block, sends notes. Cuts. Runs the strangers, the measurements and the screening. Keeps the record. |
| **Builders**, up to ten agents at once | One place or one creature each, with *all* the shots that belong to it, in a folder of their own, working from `kit/BRIEF.md`. One of them is the sound, from the first hour. |
| **Strangers** | Fresh agents who are shown frames and told nothing. One reading each. |

A small film needs no builders. Be each of them in turn, in the same order; the order is what matters. Leave out the wall if nothing is new, the queue, and 1920 if nobody will see it large; keep the page, the blocks, the verdict, the stranger and `check`.

## The steps

**1. She tells it.** `make.py saga/NAME new` makes a private folder. Her words go into `WORDS.md` as she said them, dated, and stay the highest authority: at the end you check the film against that file and not against your memory of it.
Ask only what you cannot settle. When something she wants has no picture yet ("the thing they learn"), say how it could be *seen* and let her correct you. What she leaves vague on purpose stays vague.

**2. What it looks like: the wall.** Only for what is new. Up to three boards, one question each, two rounds. See *The wall*, below.

**3. The page and the clock.** `kit/blank/PAGE.md` says what goes on it: what happens in ten lines, how this film speaks, who has which outline and colour, one paragraph a shot. `clock.py` has the shots, the cut and the cues, and beside every
shot *what the viewer knows at the end of it*. Then read the page once against the list at its foot. Several things that we later drew again could have been found there, for nothing: two people in one colour, a light with no source, damage that had healed by the next shot, an effect shown before its cause.

**4. Shared parts first.** Whatever two builders need (the person, the vehicle, a place seen from many sides) is made in the first half hour by the one it belongs to, with a docstring that says how to use it and an empty file named `..._READY` beside it.
Nobody waits: the others block with a stand-in.

**5. Everybody blocks everything.** Half an hour. Right framing, right side of the screen, right change of light, at the right second, all of it moving. `make.py NAME join rough` gives a film with grey cards where something is missing, and with sound once `make.py NAME sound` has been run. **Nearly every
large mistake in the pictures could be seen at 640 pixels in the first hour.** A few finished shots would have hidden them.

**6. Look, and write notes.** See *Notes*. Block again after each round, so that the film in your hands is always the best there is.

**7. A stranger reads the rough cut.** See *Strangers*. Mend in this order: what happens, why, who, where. Never the finish. Then a new stranger. Three or four readings a draft.

**8. Finish, weakest first, and let nobody wait.** Start `saga/kit/worker.sh NAME` twice, in the background, as soon as the first shot is right. A builder who has measured a shot hands it over (`desk.py NAME hand A`, or `touch out/NAME/ready/A`), and it is drawn at 1920 while they go on.
After any change: hand it over again, and it is drawn again. You approve or send a note from the *blocks*, not from the finished frames. `desk.py NAME state` says where every shot stands; `desk.py NAME cuts` puts the two pictures of every cut side by side, which is where jumps of light and of place are found.
**Then somebody looks for mistakes and for nothing else:** a new pair of eyes, every finished shot, one question (*what went wrong in the drawing?*), a table with place, second, how sure, and whether one would see it on a phone. On film 4 that took an hour and gave 24 rows for 84 shots which the director had looked at many times; nine rows were one wrong number in a shared part. Do it with the first ten finished shots, not with the last: a fault in a shared part is in all of them. **And once more over the shots that were repaired,** with another new pair: a repair is a new drawing that nobody has looked at. Over 30 repaired shots that took 17 minutes and found five things that mattered. **And a second stranger over whatever only one has seen:** over the other 53 shots, 18 minutes, twelve rows, six of them visible on a phone. The director had gone over the same shots just before, with the right question, and had found nothing: whoever made a picture sees what it means and not where it stops. A fourth, over the 19 shots repaired since, still found nine; two of them the repairs had made. The number does not fall with the readings (24 in 84 shots, 15 in 30, 12 in 53, 9 in 19), so plan two, and stop when what is found would no longer hurt somebody who sees the film for the first time. **Cure the cause, not the sign:** a face that ended at a dark floor got light on the floor, and was still sunk in it. **Then compare the finished frames with what you approved:** `desk.py NAME pairs`, and ask `desk.py NAME shake` whether a body jumps there and back under a moving camera, which no still shows and no stranger sees, and `desk.py NAME flips` what changes and is as before again within four drawings. Shared parts go on changing while others draw; a better light on all bodies had made the most important one in the film black on black, and outlines of one pixel are bold at 640 and gone at 1920. At the very end, once: `desk.py NAME stale` (is any finished shot older than its code?), and `desk.py NAME big` for somebody who has seen nothing yet and is told to look for mistakes only, never for taste.

**9. Measure it, then look at it large.** `make.py NAME check CUT` reads every frame: flashing (limit 25% of any patch), buzzing lines, length, loudness. Do it on the finished cut: two shots that pass alone have failed together. Then open every shot at 1920.
Two faults (a sleeve that looked like a hook, lines that shimmered) had been passed four times on sheets of small pictures.

**10. Show her.** See *Showing it*.

**11. Do her notes, all of them.** Save them word for word. Go through them a sentence at a time; each becomes a line on the next page, with a button that shows her where it was done. Send the *same* builders again: they know their shots. A full revision took two and a half hours,
readings included. You may add what the film needs. Whatever you add is listed apart, each with what the film does without it, and she can keep it, change it or cut it.

**12. Write down what it taught.** The journal first, then the rule in `STYLE.md`, `TASTE.md` or here. Commit as you go. Push when she says so.

A test of these pages: another model, given nothing but this repository and three sentences, made a film of 11 seconds in 48 minutes, and a stranger could retell it. At 640 a block took it about two minutes a shot; `time A` tells you before you wait.

## Notes

The second film took about a hundred notes. One that works has five parts, and one shot gets one note. (This one is shortened.)

> **D7 is right: keep the staging, and the folding.** *(what must not be touched, or it will be improved away)* **The last frame is still a grey box.** *(the one thing in the way)* **Make every crease lead to the lamp:** *(what the picture is for)* five to seven leaves
> of clearly different value, no two neighbours alike, all their creases running to the corner where the lamp is. *(the smallest cure, with numbers)* **The eye should slide down every fold to one yellow point.** *(how one will know)*

- Judge the block, never the report about it. Quote the stranger: "a big round white hatch" moved more than any adjective of mine.
- Say when a shot is right, by name, and stop. If the clock moves, move it yourself and tell everyone it touches. The sound always is.

What they had to correct, counted by hand: 155 things. The table is the checklist in `kit/BRIEF.md` now, because each of these is something the first brief had not said, or had said only in passing:

| | share | |
|---|---|---|
| it cannot be seen | **34%** | dark on dark, too small, covered by a hand, drowned by something brighter |
| one cannot follow what happens, or why | **22%** | no cause in sight, no source for the light, no slow half before a fast one, nothing happens |
| it looks like something else | **12%** | a searchlight like a porthole, a scar like a slice of kiwi, sparks like a flag |
| it does not agree with its neighbours | **10%** | brightness, a count, a colour that belongs to somebody else, damage that has healed by the next shot |
| the light is a flat flood | 7% | |
| a face says the wrong thing | 6% | half-shut lids are sly |
| it flashes, or its lines shimmer | 6% | |
| a small flaw | 4% | |

## Strangers

`make.py NAME read CUT`. A stranger is for **who, what, where and because of what**. Eleven readings of two films found what the makers could not see: a gaze in the wrong direction, a searchlight that was "a hatch", an effect without a cause.

- **Seal your own verdict first** (the tool will not start without it). Mine was mostly right, and once quite wrong: I was sure that a shot explained itself, and it did not.
- **They see four frames a second.** What is over in less than half a second may fall between two of them; ask with `--fps 8` before you call it missed.
- **Read a doubtful beat alone.** `join NAME --only "A D F"` cuts out the beat with everything it refers to, half a minute of film; a new stranger reads that at 6 frames a second, with three questions. It takes three minutes. A greeting in light that three strangers had "missed" was understood at once, every flash of it: at two frames a second the pictures had not contained it. And a scene that three had really missed was shown to be mended before the film was joined again.
- **When the same beat fails twice, the cure was in the wrong place.** Nobody knew why a captain drew his gun. We mended his face. The fault was one shot earlier: the picture that told him the truth did not say who had done it.
- **Landed, half, missed.** What comes only in answer to a question is half. A stranger who lists every step in the right order and then says "I couldn't tell why" has *missed* it.
- **Same passage, same questions, new stranger:** then the difference between two versions is a measurement.
- **Never ask one about pace or beauty.** All seven who read the whole second film were bored by the same stretch. They saw stills and heard nothing. Ellie, who heard it and saw it move, did not mention it. Trim the ends of shots on their word, and nothing more.
- They are models, and share our taste. A person who has not been told anything has still not watched one of these with the sound on.

## The wall

A private page, one question to a board, six to twelve pictures that hide who made them. She says **keep**, **steal a bit** or **kill**, with a few words. `wall.py` builds it and reads her marks back; what she said goes into `TASTE.md`.

- **A board is a question** ("what is their boat like?"), and the brief for it is in her words. *Its nouns decide the answers:* asked for "the yard", four ships stood on a quay, in orbit. Asked how the work is done where nothing falls, the next round was right at once.
- **She picks what something has happened to:** a brow that was broken and laced, a ring that has come loose. Not costume.
- **Do not predict her. Ask.** My sealed guesses were right one time in six, then about three in eight.
- **At least two pictures on every board are our own.** Over two rounds generators were better at faces and postures; code was better at how a thing works, and at anything that moves. A moving picture is a silent loop (`clip`): check that its ends meet and that it does not flash.
- **A winner becomes a paragraph,** and the thing is built from the paragraph. The witch is settled and does not go up.

## Showing it

`make.py NAME room` makes the page from `screening.py`, which you write new for every film. It plays the film in one frame with the scenes marked under it, takes notes at the second they belong to, lists what she asked for with *Show me*, and lists what you added with *Keep, Change it, Cut it*.

- **Test it on a bad line before you send the link** (`node saga/kit/room_test.mjs out/NAME/screening bad`). The first draft's page skipped to the next reel when the connection dropped. Ellie wrote that a whole scene "wasn't in the draft I saw". It was in it, at 1:51.
- **She is often on her phone, and then she wants one file:** `onefile.py NAME "Title"` makes a second page with the whole film on it, and a button that saves it (720p under 32 MB; 1080p in parts). `node saga/kit/onefile_test.mjs out/NAME/onefile` drops the line in the middle of a part and compares what arrives, byte for byte. No link before every file is up: she opened one too early, and her phone froze.
- Private, always: the page belongs to her, and she shares it or not. New file names for every draft. After uploading compare sizes and sums with what is on disk.
- **The message to her is short:** the link first, what changed in her terms, what you added, what you could not judge (nobody who made it has heard the sound). One question at the end, or none.

## Image generators, and the record

- **For light, no.** They were tried against one old engraving, blind, and lost (`trial/README.md`). **For design, on the wall, if she wants them for this film.** How to ask: `IMAGE_MODELS.md`. Never her face, continuity, a gaze, motion, or anything after the page is written.
- **The first generated picture used for a film ends the sentence "no image generator was used" for that film,** for good. So she decides per film, before the first one. No generated pixel is ever in the film, and no generated picture is ever committed.
- `PROVENANCE.md` is begun on the first day, on every film. Three columns: **what Ellie originated** (her words, dated), **what Claude made** (including every line she only approved), **what anything else contributed** (tool, date, prompt, what was adopted, what was refused).
- The credits say only what the record supports. *Without:* "By Ellie Lockhart [what she did]. Images, animation and sound made in code written by Claude, an AI model, under her direction. Setting developed with Gemini, an AI model. No image or video generator was used."
  *With:* the same, and instead of the last sentence: which design began from a picture by which generator, that Ellie picked it, and that no generated picture appears in the film.
- Festivals differ (Sundance wants any use disclosed, Dublin bars AI altogether, Manchester bars generated final images): look it up before entering. For US copyright, prompts alone do not make an author, and our code is written by a model; **what Ellie writes, chooses, orders and sets by hand is the strongest claim she has.** That is a reading of published guidance and not legal advice.

## What is private

The story of an unfinished film, her notes on it, its frames, and every generated picture. None of it goes into this repository, a commit message, a journal here, or a prompt to an outside service. The film's folder is ignored by this repository and has a history of its own.
What a film taught goes public without its story ("a searchlight seen from the front is a porthole"). `CARRYOVER.md` learns the film's facts on the day it is released.

## What it costs

| | agents' runs | their hours | tokens they reported | on the clock |
|---|---|---|---|---|
| two rounds of design (31 and 23 pictures) | 6 | 4 | 1.5 million | 2¼ hours, and Ellie marking |
| draft 1, 4:07 | 13 | 15 | 3.4 million | 3½ hours to a finished cut |
| draft 2, 4:20 | 9 | 11 | 2.3 million | 2½ hours, from her notes to the link |
| film 4, draft 1, 6:33 in 84 shots | 14 builders, six of them more than once; 5 strangers; four to look for mistakes | 28½ | 6.9 million | 7 hours, one of them lost to a usage limit; there was a film to show after 4¾ |

One machine, 32 threads, no graphics card. About 6,500 finished frames at 1920 (4,000 for the first draft, 2,500 for the second), about two hours of rendering a draft, at low priority, while everybody else worked. More builders than ten would probably not have helped: the machine was full, and so was the director.
Film 4 had fourteen, and it did help, because nobody waited for anybody (step 8): 15,400 frames were drawn at 1920 in 153 hand-overs, 8,200 of them are in the film, and three workers were busy from the first hour. The half that was thrown away paid for five rounds of notes. **Expect the usage limit in the small hours: finish a film that can be shown first, and make it better afterwards.**

## If something goes wrong

- **Agents die** (the network dropped in the middle of eight). Have them write as they go, and send them on from where they were. Nothing was lost.
- **The machine can be brought down.** A mistyped number started 161 render processes, filled 33 GB, and took Ellie's desktop with it. The kit limits itself now, and with more than two builders **everything heavy goes through one gate, `saga/kit/gate.sh COMMAND`**: a fixed number of places, each with a ceiling, and a ceiling over all of them. A night with fourteen builders and two workers ran through it at a load of 30 to 40 and never took more than 18 of 31 GB. Commit before you try something new.
- **When two stagings of one beat have failed, the beat is wrong.** Go back to what happens. One shot took three versions because I went on repairing how it looked.
- **A verb nobody can perform** ("she walks") is found by reading the page's verbs before building, or in the last hour. Five seconds of it have to work first.

## What we stopped doing

- **Two rough cuts, one of them disobeying the page, and Ellie watching both.** It was the heart of version 1 and never happened once. A finished draft and her notes did it better; the disobedience lives on in what the director may add.
- **Planning in grey, without the film's lights.** Every beat here happens to a light, and grey has none. `board.py` still draws the plan of a place from above, and a light animatic for films made with `coven.py`.
- **Scoring a generated picture by a number.** A critic deleted the witch from one and the score did not move.

## If you are not Claude Code

Builders are whatever helpers you have, or yourself in turn. A stranger is any fresh session of any model that can look at pictures: `read --pack` makes the sheets and the prompt. The page is static files with a *Copy my notes* button. Everything else is Python and ffmpeg.

---
*Changes.* 2.1 (23 December 2026): shots are handed over and nobody waits (step 8); what stills hide (`shake`, `pairs`, `stale`); a doubtful beat is read alone; one gate for memory; one file for her phone; from the fourth film. 2 (22 December 2026): rewritten from what was done; the film kit; the table of corrections. 1 (21 December): the plan, after four critics.
