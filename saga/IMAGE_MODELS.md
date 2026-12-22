# Image models, for looking at (December 2026)

> **We tried them for deciding light and they lost to one old engraving** (21 December, `trial/README.md`). They have since been used for design, on the wall, in two rounds (`MAKING.md`, `TASTE.md`).

What the current image generators are, what they cost, and how to put a question to one. How they fit our method is `MAKING.md`; read that
first. **Nothing they make goes into a film.** Compiled 21 December 2026 from vendor pages and published tests. The tables are other people's
claims, and several testers sell a competing tool. **What we have seen ourselves is in "What happened when we asked".** This page will date quickly: re-read prices
and names before spending.

## The two you asked about

| | **Nano Banana 3** (Google) | **ChatGPT Images 2.6** (OpenAI) |
|---|---|---|
| id, released | `gemini-nano-banana-3`, 8 Dec 2026 | `gpt-image-2.6-sunburst` (careful), `-flare` (quick), 4 Nov 2026 |
| not to be confused with | `gemini-3-pro-image` is Nano Banana *Pro*, an older model | `gpt-image-2`, which shuts down 10 Feb 2027 |
| pictures you may send | 14 | 16 |
| locking part of a frame | a hard mask; good at 2048 px, unreliable at 512 (one vendor's test) | a mask that is guidance only; circles and arrows on a `markup` layer |
| keeps our camera? | mostly, when told to; best with a mask | approximately; better at the sense of a scene than at strict geometry. In a published test it deleted a mountain range after being told to keep the composition |
| admits to | left/right confusion, sticky poses, imperfect characters | imprecise placement, characters that change between pictures |
| repeatable? | no working seed | no seed documented |
| 16:9 sizes | 1344x756, 2720x1530 | 1536x864, 2048x1152 (sides are multiples of 16, so **not** 1920x1080) |
| price, API | $0.034 at 1K, $0.050 at 2K | about $0.03 at 1536x864 medium (computed from their calculator) |
| price, OpenArt | 30 credits at 1K, 38 at 2K, with references | 30 credits at 2K medium with references |
| without an API bill | **Google Flow: 0 credits**, 20 a day free, 150 on Plus/Pro. A person drives it | `$imagegen` inside Codex on a paid ChatGPT plan. The Codex installed here names the *older* `gpt-image-2` |

**No seed means a picture cannot be made again.** Keep the file, the prompt and what was sent, or it did not happen.

## The others worth knowing

| model | why it is here | catch |
|---|---|---|
| **FLUX 3.1 Image** (3 Dec) | cheapest useful one on OpenArt: 10 credits with ten references. Its own API adds an exact mask and boxes that place things | OpenArt shows neither |
| **Z-Image-Turbo + control file** (local, Apache 2.0) | **takes a real depth map, line drawing or pose.** Our scenes produce exact ones (`board.clay`). Nothing hosted we found, except Adobe's Structure Reference, does this | needs a reboot (driver mismatch), ComfyUI in its own folder, and tens of GB. Should fit 12 GB; untested |
| **Krea 2** | ten weighted style references; public woodcut, linocut and engraving add-ons | not on OpenArt |
| **Seedream 5.5** | in the one side-by-side we have, it kept the composition where GPT Image did not. 13 credits | one author's frames |
| **Recraft V3 Vector** | built-in *Engraving* and *Linocut*; takes a list of colours; real SVG | one reference; that vintage is on its own API |
| Nano Banana 2.1 | Google's own scores put it *above* 3 for stylisation | |
| Midjourney V9 | for you to browse looks by hand | no API found; terms reportedly bar gore |

**None of them promises to keep to sixteen colours.** To compare one with ours, put *both* through `board.snap` the same way. By itself it leaves out the owned
registers (4 to 7, D, F), because plain nearest-colour turned desert sand into the lamp; that also strips the lamp and her skin from our own frames, so allow those by name where they belong.

**Gore.** Nobody publishes a refusal rate for gothic horror. Expect mood, ruins and threat to pass and wounds to be patchy. Board the moment before and the moment
after; the blow is drawn in code. Do not try to talk a filter round.

**Privacy.** Google does not train on paid API use, and does on unpaid AI Studio use. OpenAI's consumer terms allow training unless opted out. Nothing unreleased
goes to a service that trains on it unless Ellie says so. **OpenArt's terms**, read 21 December: creations are private by default, it claims no ownership of output, and
prompts and references go to the model makers under contracts that "limit their use". They do not say whether anyone trains on uploads, or how long references are kept. So: grey blockouts of a design already published, yes; anything unreleased, ask Ellie.

## Which one for which question

| the question | ask | send |
|---|---|---|
| what might this place be? (keep a paragraph, not the proportions) | FLUX 3.1 or Nano Banana 2.1, four at once | words only, or old prints. Nothing of ours |
| where should the light fall in this shot? | Nano Banana 3 **and** a second maker's model (GPT Image 2.6 or Seedream) | `board.ask(frame)['grey']`: no shadow, no lamp, 2048 x 1152 |
| what fills this sky or this ground? | Nano Banana 3 with a mask | the same grey + `board.only(c, -1)` (white is what may change). Google's own API only: OpenArt has no mask field |
| does this cut hold together as a sequence? | nobody: use the animatic | |
| what does she look like from there? | nobody: turn the model round | |

## Asking well

Every pattern below is adapted from a published guide or test. Patterns 1 to 4, 6, 7 and 8 have now been run on six frames; the rest have not.

1. **Send the grey, never the engraving.** Lines read as texture, and the model will copy them or fight them.
2. **Say what the picture is, then what may change.** "Image 1 is a grey blocking render. It is the only source of truth for camera, crop, horizon and every silhouette. Do not reframe, recentre or zoom."
3. **One question.** "Light it with one low warm lamp at the right edge of frame. Everything else falls to near black. Change nothing else."
4. **Ask in a language we can speak.** "As a two-block woodcut: flat black, one mid tone, bare paper for light." Not a photograph: a photograph answers with rust and film grain.
5. **State the problem, not the genre.** "A face lit only from below, four fifths of the frame black." Never "gothic witch with lantern", which buys everybody's gothic witch.
6. **Say what is there, not what is not.** "An empty waste, one lit window", not "no people".
7. **Describe only what the crop shows.** Naming boots in a close-up pulls the camera back to find them.
8. **Send and ask for the same shape.** A different ratio re-lays the scene.
9. **No living artist's name, no living person's likeness.** Old prints by role instead: "Image 2: how light is cut only. Do not copy its objects."
10. **Two steps at most from the original.** Repeated edits drift. Go back to the grey frame and ask again.

## What happened when we asked (21 December, seventeen pictures)

Six shadowless greys (`board.ask`), one line each to say with light, two models, one retry where the outlines failed. Prompts and hashes: `trial/README.md`.

| | Nano Banana 3 | GPT Image 2.6 |
|---|---|---|
| kept every outline, first go | **6 of 6**, near enough traced | 3 of 6: it repainted a hat, a face and a cloak |
| failed our check anyway | 2: it opened her eyes wide and turned them on us; it gave her a hand | |
| after one retry naming what had moved | both passed | all three passed |
| kept to three flat tones | loosely; it likes to cut marks, and once printed in brown | strictly |
| refused | none | none |

- **It cost 601 credits, not the 574 quoted.** The difference is what nine GPT pictures at 33 instead of 30 would come to; probably because the quote left out the picture we sent. Allow a tenth over.
- **Name the outlines that matter and they hold.** "Trace it: above all the lower edge of the brim, the width of the face, the horizon." Put this in the first prompt, not the second.
- **Say how open the eyes are and where they look,** or they will be opened and pointed at the lens.
- **Both made her handsome.** The sculpted nose was tidied, the jaw squared, ten years removed, even when told not to. Never ask one for her face; we had said so already.
- **Our grey misled one of them.** The strip of far ground just under the skyline comes out dark, and GPT took its lower edge for the horizon.
- **Describe the sky every time.** The one prompt that did not say it was dark got a white one.

## What happened when we asked them to invent (21 December, twenty-six pictures and three clips)

Text only, no picture sent: a masked dockworker, a cargo ship, a subspace tunnel (`boards/round1/`; every request is in `requests.json` word for word, with hashes).

- **An open question gets the average answer.** Four makers, one brief, no idea supplied: four gas masks with a hose and an orange strap; three long boxes and a runabout; four insides of an animal.
- **Forbidding the average helps; supplying an idea helps more.** "Not for breathing, one a child could draw" gave two real masks out of two. One odd idea each ("a mask for listening to a hull", "a ship jointed like a
  caterpillar", "threads hanging in rows, one of them cut") gave twelve pictures no two of which are alike. They are good at drawing an idea and poor at having one. So the ideas come from Ellie or from us, and nobody asks a generator "what should it look like?"
  **But the average answer won.** Ellie, not knowing who made what, picked one of the four gas masks as the base for her lead. So hang one of the average answers every time: it is the one an audience will read at once.
- **Our own twelve, built by three builders who saw none of this, were as far apart as those,** because each had been given its idea too.
- **A clip can be made to close on itself** by giving the same picture as first and last frame (Veo 3.1 takes both). It gets home by cross-fading the detail: fine for judging a mood, no use for timing.
- **A clip does not do as it is told.** One of three ignored "the ship travels past the threads" and invented an event of its own. It is on the board, and says so.
- **Starting from a picture she had chosen works.** Round 2 sent the picks back with "take only the mask from this one, only the clothes from that one, remove the vest and the holsters", and got what was asked for three times out of three (`boards/round2/`).
  A place with no down is harder: asked for a yard with no floor, it still hung a container from a crane hook. Round 2 cost 597: eight pictures 277, two clips 320.
- **Cost:** 1,025 credits: 181 for the first fourteen pictures, 364 for the next twelve (larger, dearer models), 480 for three eight-second clips at the lightest setting.

## Running one at home (looked into 21 December, parked by Ellie)

From model pages only; nothing was installed or run. The machine has a 12 GB RTX 4070 and 32 GB of memory.

- **A cold reader that is not Claude:** Gemma 4 12B, quantised GGUF, about 7 GB, Apache licence. The most useful of these to us. Test it on *Found* first, where we know what readers said.
- **Pictures that keep our layout:** Z-Image-Turbo with its Fun-Controlnet-Union (depth, grey, edges, pose), Apache; needs quantising to fit. FLUX.2 klein 4B, Apache, about 13 GB, is a tight fit.
- **Not worth it here:** local video, 3D (TRELLIS.2 wants 24 GB), music and speech.
- The graphics driver and the running kernel did not match that day, so the card was unusable until a restart.

## Calling one from a script

See Google's [image guide](https://ai.google.dev/gemini-api/docs/image-generation) and
[developer guide](https://aistudio.google.com/learn/nano-banana-3-developer-guide); OpenAI's [image guide](https://developers.openai.com/api/docs/guides/image-generation) and
[prompting guide](https://developers.openai.com/api/docs/guides/image-prompting). Through OpenArt an agent can do it directly, and must quote the credits and ask which project first.

## Sources

Google: [changelog](https://ai.google.dev/gemini-api/docs/changelog), [pricing](https://ai.google.dev/gemini-api/docs/pricing), [model card](https://deepmind.google/models/model-cards/nano-banana-3/), [Flow limits](https://support.google.com/flow/answer/16729550?hl=en), [terms](https://aistudio.google.com/docs/terms).
OpenAI: [launch](https://openai.com/index/introducing-images-2-6/), [deprecations](https://developers.openai.com/api/docs/deprecations), [pricing](https://developers.openai.com/api/docs/pricing), [Codex images](https://learn.chatgpt.com/docs/image-generation).
Tests: [Figurement on masks](https://figurement.com/blog/nano-banana-3-the-surprisingly-hard-task-of-leaving-a-product-alone/), [MeltFlex on massing models](https://www.meltflexai.com/blog/nano-banana-3-architecture-prompts), [fal on grey blockouts](https://blog.fal.ai/from-clay-3d-render-to-a-real-action-short-a-3d-to-ai-pipeline-with-total-control/) (all three sell related tools), [Heina's repaint loop](https://github.com/michaelheina/threejs-cinematic-skill-for-agents).
Others: [FLUX pricing](https://bfl.ai/pricing), [Z-Image control](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1), [Krea 2](https://www.krea.ai/docs/developers/krea-2/overview), [Recraft styles](https://www.recraft.ai/docs/api-reference/styles). OpenArt credits were read from Ellie's account on 21 December.
