# Storyboarding: how Ellie, Claude and an image generator plan a film

Version 1, 21 December 2026. Version 0 was given to four critics who had not seen it made; what they broke and what changed is at the end. Tools: `saga/board.py`. Models and
prices: `IMAGE_MODELS.md`. Evidence: `FIELD.md`. **Tried and dropped for lighting**, 21 December 2026: a list written from two generated pictures lost to a list written from one Doré engraving (`trial/README.md`). Whether they help with *design* is untested; the wall will say.

## Why we need one

*Found* had exact timings, lenses and poses, and no board. She looked away from the danger, twice, because in the code a gaze is the number -24. A stranger saw it at once. Nothing
anywhere said what each shot had to tell the viewer, so nothing could fail.

## The idea

**We plan in the film's own light, moving, before a single line is cut. A generator may be asked a question on the way. No picture it makes goes into the film, and whatever we adopt from it is written down.**

*Flow* was planned this way: plain sets, figures in key poses, lights, a camera walked through them, sketch music. We get there faster, because our plain version and our finished version are one model with the engraving turned off.

## The loop

| | what happens | who | what it can fail on |
|---|---|---|---|
| **1. Talk** | What changes, who causes it, and the picture it ends on. Claude writes five to eight lines, each with *the viewer now knows*. | **Ellie's words first.** Claude after | a line nobody can finish |
| **2. Plan from above** | **Read the page's verbs first and ask the model whether it can do each one** ("she stands", "it walks"): a verb nobody can perform is found here or in week three. Then one overhead a place (`board.overhead`): lamp, bodies, paths, cameras. Each shot gets its screen sides at first *and* last frame. `CARRYOVER.md` is read here. | Claude | an eyeline or a lamp that swaps sides |
| **3. Two rough cuts** | The whole film twice, moving, in flat registers with real lights and scratch sound: `board.rough`. One keeps to the page. **One disobeys it.** | Claude | a beat whose light change cannot be seen |
| **4. Ellie watches both** | At speed. Where was she bored, lost, moved? Not panel by panel. Stills only for the beats she names. **Most of her time goes here.** | **Ellie** | her word |
| **5. A stranger reads it** | Seal the *now knows* column, then a cold reader narrates. Before the first lock, one real person watches with sound. | a reader; a person | any story fact missed, or half a mark on the turning point: back to 3 with a **new** reader |
| **6. Lock** | Story, cuts and light together. A light changed after this means reading that stretch again. | **Ellie** | |
| **7. Two shots first** | Engrave the turning point and the darkest shot, in sequence. If something that read flat no longer reads, the surface is wrong, not the story. | Claude | a fact lost under the lines |
| **8. Render, read, record** | The film, its cold read, the journal, `CARRYOVER.md`, the provenance table. | Claude; Ellie watches once | a missed fact goes back; it does not go in a diary |

Until 6 the page is a guess, and a better ending found in 3 wins.

**When neither cut works,** go back to 1 and change what happens, not how it is shot. Two failed stagings of one beat mean the beat is wrong.

**Every change of light on the page is checked twice in the rough:** is it more than a few dozen pixels at 1920 (a far lamp was not), and is the way clear from the lamp to what it is meant to light (a beam once stopped on a rib)?

**Walks, fights and anything carried** are not held poses. Block them moving, with crude figures. No film is planned round an action until five seconds of it work. A fight's page also says the distance, who has the upper hand, and what each exchange changes.

**Checking.** Each line of the page is answered with a frame number, and a measurement where there is one. "Looks right" is not an answer. One named fault a round, every version kept, two rounds unless something other than Claude's opinion says a third is helping.

**The strip.** `board.rough` prints the film's registers as one band. Ask one thing of it: does each owned colour arrive once, when it should? In *Found*, white is meant to be the searchlight, and the strip shows white on screen from the first frame, because the stars are white too.

## The wall: where Ellie marks draft art

A private page, one question to a board, six to twelve answers. She opens each picture and says **keep**, **steal a bit** or **kill**, with a few words and
notes on spots; then picks the one she would take, says what the next round should try, and only then sees who made what. `wall.py` builds it and reads her marks back.

- **A board is a question** ("what is the Pastor's boat like?"), not a mood. Every board has at least two of our own code sketches on it, unnamed, so a generator has something to beat.
- **What she says goes in `TASTE.md`**, in her words, with the picture it was about. A look earns a rule after she has said it on two boards.
- **A winner becomes a written brief**, and the thing is then built from nothing in code. If the winner came from a generator, the credits of any film that uses it say so.
- **The witch stays off the wall** as a design; she is settled, and both models kept making her handsomer.

A picture on the wall may move (`clip` in the board's json: a silent loop, eight seconds or so). Before a loop goes up, measure two things: that the last frame meets the first, and that it does not flash (`saga/flash.py`, which looks patch by patch: an average hides it). Names are hidden until she finishes, so a board's note points at a picture by its number.
Do not make her judge the same design twice, still and moving. If the designs need not compete, say so on the board and ask where each belongs.

## Where a generator comes in

**Not for light, since the trial.** Ask an engraving. The six steps below are kept because they are how any outside picture is read, an engraving included. The one use still open is design, on the wall: many different answers
to "what is this thing like?" It gets **two boards**. If Ellie keeps or steals from no generated picture on either, we stop asking.

Two questions are worth asking one. Both belong between 1 and 6, **never after the lock**. The research disagrees about which is the better use: one report favours places, two favour light. Nobody has compared them properly.

**A place we have never built.** *"What might this be?"* Words only, or old prints. Four at once. Keep one paragraph of what surprised us. Take no proportions from it: those come from photographs, prints or measurements. Then block it in code.

**The light in a frame we have already staged.** *"Where could the light fall?"*

1. Ellie's written intention for the light, and our own lit frame, exist first.
2. Send `board.ask(frame)`: shadowless grey, 2048 x 1152, with the written line attached. Our flat frame has our answer in it, so do not send that.
3. Ask two different makers' models the same single question, as a woodcut and not as a photograph.
4. Lay our outlines on the answer (`board.overlay`) and go round it shape by shape: there, in place, same size? If the horizon, a body or the lamp has moved, or anything has gone, throw it out. One retry.
5. Write what differs from *our lit frame*, by pattern and ratio and not by level (they will always want it brighter). Each line is a cause, a place and an amount. Strike what breaks `STYLE.md`.
6. Put the picture away. Try the lines one at a time in the rough cut. Keep a line only if it helps the beat.

**Never ask one for:** her face, continuity, which way anyone is looking, motion, or the blow.

**Before you ask at all,** try the question on an old engraving. It is free, it stops nothing, and Doré has been good at this for some time.

## The one-way door

The first generated picture used for a film ends the sentence "no image generator was used" for that film, permanently. It does **not** otherwise change much:

- Every film here already has to be declared as AI-made wherever that is asked. Sundance wants any use disclosed. Dublin bars AI altogether, so it is closed to us either way.
- Manchester bars generated *final* images. Storyboards look to be outside its rule; code written by a language model is not mentioned. Ask before entering.
- For US copyright, reference that is not incorporated is the least of it. The Copyright Office's view is that prompts alone do not make an author, and our drawing code is written by a model. **What Ellie writes, draws, orders and sets by hand is the strongest claim she has.** This is a reading of published guidance and not legal advice.
- "It was only reference" does not answer the people who object on grounds of jobs, energy or training on work taken without asking. We say what we did and do not argue it away.

So: Ellie decides per film, before the first one, and the trial below uses a scene that will never be released.

## The record

`saga/boards/<film>/PROVENANCE.md`, begun at step 1, on every film. Three columns, in this order: **what Ellie originated** (her own words, dated, unpolished; her scribbles; numbers she set), **what Claude made**, **what anything else contributed** (tool, date, prompt, what was sent, what was adopted, what was refused).
If Claude drafted a line that Ellie approved, it says so. Generated pictures stay in `saga/boards/<film>/gen/`: git ignores it and no renderer reads it. They cannot be made again, so they need a private backup; commit their hashes.

Credits use only what the record supports:

> *Without:* By Ellie Lockhart [story, boards, edit: what she did]. Images, animation and sound made in code written by Claude, an AI model, under her direction. Setting developed with Gemini, an AI model. No image or video generator was used.
>
> *With:* the same, ending: Images generated with [models] were used as reference for [light, places] in planning, and some of their ideas were adopted. No generated image appears in the film.

## The trial: is a generator worth it?

Written so that it can say no. **It said no.** C beat A on two frames of six and B on two; the bar was five (`trial/README.md`).

- **Material:** six frames of a scene made to be thrown away: wides, close-ups, and one with the lamp out. Each has its sealed line.
- **Three ways of improving the light, each by a fresh agent that cannot see the others:** (A) from the page and our own frame; (B) the same and one public-domain engraving; (C) the same and one answer each from Nano Banana 3 and GPT Image 2.6. At most seven changes. Another agent builds each list without knowing where it came from.
- **Judged:** only our own rendered frames. Ellie sees C against A and C against B, twelve pairs, sides shuffled, and says which goes in the film and what is wrong with the other. Two people who have been told nothing say what is happening in each.
- **Cost:** 68 OpenArt credits a frame, 408 for six, 816 at most with a retry each, of 6,800. It came to 601, for seventeen pictures; the quote had said 574. OpenArt's terms are summed up in `IMAGE_MODELS.md`.
- **Drop generators if** C wins fewer than five of six against A *or* against B, or loses a beat that A or B kept, or more than half its pictures fail step 4. If C beats A and not B, we use engravings. Six frames can only show a large advantage, and only a large one is worth the door.

## What the critics said

Four fresh agents, 21 December: a story supervisor, a methods reviewer, a hostile reader (as an artist, a festival programmer, and Ellie in two years), and one told to plan an invented film with it.

| what version 0 did | what was wrong | now |
|---|---|---|
| planned in grey under one flat light | **found by two of them separately.** Every beat in this series happens to a light, and the grey pass has none: frames with and without the beam came out identical, and so did a look left and a look right. The fault this document opens with would have got through again | `board.rough`, in the film's own lights |
| sealed the page first | "*Flow*'s statues would have been a breach of contract" | a guess until the lock; one cut must disobey |
| asked Ellie to pick thumbnails by number | the film is in the cuts, not the panels | she watches two whole cuts |
| gave the cold read no pass mark | *Found* scored half on its turning point and went out | a miss goes back, with a new reader |
| scored a generated frame with `board.drift` | the reviewer **deleted the witch and the score did not move** | the score is gone; outlines and eyes |
| sent a grey frame with a cast shadow | the answer was already in the question | `board.ask`, no shadow |
| said the generator decides nothing and survives "only as a list" | a list of lighting changes *is* a lighting design | "whatever we adopt is written down" |
| would have run the trial on *Found* | it would have spent *Found*'s clean sentence on a test, with nothing to compare against | a throwaway scene, two controls, a way to lose |
| had nothing about a second film | the ribs change number and the lamp changes hands | `CARRYOVER.md` |
| *(used on an invented film)* `board.py` could not show a far lamp going out, cut held panels at the wrong instants, and drew an overhead with no ribs in it | the tools had been run only on the film they were written for | all fixed the same day; the page needs no finished film; `board.overhead` is drawn over the real set |
| *(the same)* had no answer to "both stagings failed", or to a verb the figure cannot perform | | steps 2 and 3 |

**Not taken.** The supervisor would delete the generator stages outright. Ellie asked for a method that uses them, and the honest answer to whether they help is that nobody knows, so they stay, off the main line, with a test. The supervisor would also cut the record to one line when no outside picture is used; the hostile reader wants it on every film. The second is right: the hard question about these films is who made them, not whether a generator was involved.

**Still weak.** Every critic was Claude, and models share taste. The real tests are Ellie using this once, and one person who is not a model watching a rough cut.
