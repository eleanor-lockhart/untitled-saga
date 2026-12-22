# The field: who else draws with code-writing models (December 2026)

What other people are getting out of language models that write drawing code, what we thought of it, and what we should take. Image and video generators are not
in this file (`IMAGE_MODELS.md`). Compiled 21 December 2026 by several research agents; most works were judged from stills or contact sheets, **none was heard, and none was
watched playing**. "They say" is the maker's word. Nobody else's pictures are copied into this repository; follow the links.

## In short

1. **Our method is now the common method.** A frame is a function of time, rendered offline, read back as contact sheets. The film side of the field is about three months old.
2. **Others are ahead of us in two places: acting, and measuring motion.** The best films compute foot slide, pops and contact gaps from the rig, and do not trust a look.
3. **We are standing on the default picture.** Left alone, these models draw night, a warm lamp, a big moon, a bare tree or a ruined arch, and one small figure. *Found* is a lamp, a planet, a ruined arcade and a small
   figure. Only the engraved line, the sixteen registers and her face are ours. The next film should be staged somewhere else.
4. **Looking at your own render is not checking it.** Several studies agree on this, and it changes a house rule (below).
5. We found no other agent-made engraving, and no agent-made distance-field portrait with its process written up. That means our searches missed any there are, not that we are first.

## Works worth opening

**Looked at by Claude for this page** (sheets and stills, not playing):

| work | what it is | what we saw | take |
|---|---|---|---|
| [**Keep Warm**](https://github.com/awesomeguy2323/keep-warm), Nov 2026 | 21 s, Blender driven from Python. A chick finds a dying star and sits on it | **The best acting we found.** Down at the light, a blink, up into the storm, a blink, down again, and she has decided. No text needed. The look is borrowed whole from big-studio features | the look table, below |
| [**Goodnight, Keeper**](https://x.com/mattshumer_/status/2103928105320763818), Matt Shumer, Sept 2026 | 192 s. A girl and a lighthouse signal each other for a lifetime | **Closest to our staging:** nearly every beat is something happening to a light. Tally marks on a wall carry the years. Figures are stiff paper dolls with round pale faces, and shot after shot is the same navy blue | a counter in the set for time; light, cut, *then* the face |
| [**The Three Little Pigs**](https://higgsfield.ai/@higgsfield.studio/blogs/from-code-to-cartoon-how-claude-built-a-3-minute-film), Higgsfield, Nov 2026 (a vendor's advertisement) | 176 s; characters are distance fields, like ours | **Closest to our technique.** Real shot design: a peephole, a letterbox, a clipboard, low angles, and a colour script that moves from noon to dusk to night. Faces go lumpy in half light | coverage: we have used three kinds of shot, they use a dozen |
| [**stillwet**](https://stillwet.art/), Alice, Sept 2026 on | models paint in a simulated oil studio, and may look | *Cleaners, Late*: one lit window laid on the pavement in panels. It is our own rule, "lit by one lamp", and as good as anything here. Others in the set are a bare tree with a moon, and a ruined arch dead centre | give the model a medium with laws; ask for a subject you would want to look at |
| [**Woodcut shader**](https://80.lv/articles/this-blender-shader-turns-any-3d-object-into-woodcut-illustration), Tamás Rolfesz, Nov 2026 (a person, no AI stated) | a test still of four solids | **Reads as woodcut faster than ours.** Paper-white lights, solid shadows, lines only at the turn between them. He found that smoothly bending lines look "wobbly and very CG" and snaps them to a few directions | see "for the burin" |
| [**Pen plotter drawings**](https://harmonique.one/posts/i-gave-claude-fable-access-to-my-pen-plotter), Marc in Space, July 2026 | dashes fall, gather into strands, become one line, stop | One idea on a third-empty sheet. It is better than most of the elaborate work here | crop to where the lines converge; judge that alone |
| [**Klad**](https://github.com/klad-app/klad), Nov 2026 | a paint program people and agents share | A hooded child, a lantern, a broken arch, a moon. Sound light, stock everything. **This is the picture to avoid making** | value thumbnails first |
| [**TryAI drawing arena**](https://tryai.dev/blog/ai-drawing-arena-colored-pencils-claude-gpt-grok), July 2026 | portraits in coloured pencil | Symbols stuck on a mask. Faces are where everyone fails | keep every version: in all eight scored runs the last was not the best (by a crude similarity score) |

**Read about by a researcher, not opened again:** [HOUNDKEEPER](https://higgsfield.ai/@higgsfield.studio/blogs/houndkeeperfable-5-2-made-an-animated-short-entirely-in-code) (its guards "jumped" because the convoy they walked beside was too fast);
[papermotion](https://github.com/francozanardi/papermotion) (the most honest log of failures); [cinecode](https://github.com/zakariaf/cinecode) (storyboard as data, with a lint); [animate](https://github.com/cth9191/animate) (panels
with time, sound and *how this becomes the next panel*); [agi-stylist](https://github.com/scpedicini/agi-stylist) (a picture translated from a reference beat one made from a description); [Surya Narreddi's flowers](https://surya.website/rling-qwen-to-paint-with-code) (comparing pairs worked
where scoring out of ten had stalled).

**What people object to.** The demoscene winner made this way drew comments that set the AI aside and still called it uninspired and "a cheesy cliche-filled crowdpleaser". We found no considered critique by professional animators.

## What the studies say

Nearly all preprints, few about pictures like ours. Numbers and doubts are in the linked papers.

- **Agents say "looks right" and are wrong as often as when they do not.** In a benchmark of agents building film previs in Blender, runs that looked at three times as many images scored under one point higher. Two thirds of low angles came out at eye level. ([VibePrevisBench](https://arxiv.org/abs/2611.15789), Nov 2026)
- **Most of the gain from revising is in round one, a little in round two.** After that unguided loops flatten or fall. Naming one fault a round and keeping the way back does better. ([RubSE](https://arxiv.org/abs/2608.24138))
- **The weak link is knowing which version is better, not making it.** Accept by measurement where there is one. ([VISTA-CAD](https://arxiv.org/abs/2612.02631))
- **A fresh critic is worth far more than the author looking again** (+21 to +24 against +2.7, human raters, 18 tasks). ([Rethinking Verification](https://arxiv.org/abs/2610.34577))
- **Claude is a kind judge of motion.** Opus 5.5 caught 81% of the animations people rejected, Opus 5 61%; written tests caught 97%. ([MotionGraphicsBench](https://arxiv.org/abs/2611.10592)) Opus 5.6 has not been measured.
- **Claude Opus 5 over-inks.** It got the figure early and then buried it in texture; more ink went with *less* recognisable pictures. ([PainterBench](https://arxiv.org/abs/2609.34195)) An engraving style is where that fault hides best.
- **A person steering makes round fifteen better than round one; a model steering makes it worse.** People's notes were 18 words and said what was wrong. ([study](https://arxiv.org/abs/2602.10473), older models)
- **Nobody has tested whether a model reads a silent film as a person does.** Our cold reader stands on this gap. *One data point of our own (22 December):* seven readings out of seven called the same passage of our second film slow. Ellie, who heard it and saw it move, did not mention it. On who, what and why the same readers were worth every minute.

## What we take

**Now, in how we work** (`MAKING.md` uses these):

1. *Looking is for breakage; a list is for checking.* Write numbered lines before building. Answer each with a frame number and, where one exists, a measurement. "Looks right" is not an answer.
2. One named fault a round. Keep every version. Two rounds, then stop unless a number or a fresh critic says it improved.
3. Every brief names the default picture and says what is there instead.
4. The cold reader keeps its job, meaning, and is never asked whether motion is good. Once, soon, the same film goes to one or two *people* with the same questions.

**For the witch, next time she moves.** At 24 fps the chick's look goes: eyes leave first; the head dips three degrees the *wrong* way; a blink covers the turn, shut about two frames in; the head goes; the body follows two to four frames
late at a quarter of the angle. `pose()` already has eyes, lids, head and body as separate numbers. We have only ever moved them together.

**For the walk, when she stands.** Lay the footprints first. Choose the speed from the step (about two steps a second, slower in a robe), never the step from the speed. Plant feet in the world. Solve knees and
ankles only, and hang the hem from them. Test slide, pops and contact in code before anyone looks.

**For the burin (untried, one test plate before it touches `STYLE.md`).** Snap line direction to a few angles inside carved patches for hair, cloth, bark and rock; keep the flowing line for skin. Let lights go to bare flat and shadows to solid black, and
cut only the turn between, with ragged ends. Approve the silhouette before a line is cut.

**What we do not take.** Constant idle motion as a cure for stiffness: her stillness is a decision. Captions. Their moon.
