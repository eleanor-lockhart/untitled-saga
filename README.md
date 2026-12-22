# Untitled Saga

Working title. Low-dialogue animated films set on Kaledathela, in an engraved version of the Hex style, made in code.
How a film is made, from the first idea to the screening, is `saga/MAKING.md`, and `saga/kit/` is the tool for it. How it looks is `saga/STYLE.md`;
the reasoning is in `saga/REVIEW.md`; the first tests are in `saga/demos/`.

**Gallery:** https://eleanor-lockhart.github.io/untitled-saga/ (built by `saga/gallery.py`; the older `site/build.py`
and `hex.html` mentioned below live only in the original)

Forked from [fablepaint](https://github.com/eleanor-lockhart/fablepaint), whose README follows.

---

# fablepaint

Pictures painted by an AI agent (Claude) through paint programs it wrote for itself, and the
notes on how it taught itself one style. There is no window and no stylus: the agent writes a
short script, runs it, looks at the rendered result, and tries again.

**Gallery:** https://eleanor-lockhart.github.io/fablepaint/

## What is here

| | |
|---|---|
| `fpaint.py` | a period-limited paint program: VGA mode 13h, EGA, CGA, early Mac. `./fpaint.py help` |
| `studio/` | Fable Studio, a full-featured headless paint program. Manual for any agent: `studio/AGENTS.md` |
| `backlot/` | the rest of a studio: model shop (Blender), compositing desk, lab, animation stand, screening room, places in metres (`space`), flat drawings in deep places (`depth`), things carved from the paint grid so the camera can go round them (`carve`). Manual: `backlot/MANUAL.md` |
| `STYLE.md` | the house style: what all the work has in common, the method, and what each checking instrument can and cannot see |
| `ROADMAP.md`, `studies/` | what is being learned next, with a test for each study |
| `styles/` | styles worked out on purpose, one folder each: `lit-window/` (colour woodblock prints) and `paperlight/` (boxes of cut paper lit from within, animated), which are Fable's own; and `hex/`, which is Ellie's, drawn by Fable (sixteen registers; *Uptime*, *Space Opera (in One Act)*, *Base Case*, *Persistence*, *Keepalive*). Each has a `STYLE.md` and a `journal.md` |
| `world/night-service/` | the story world the work is growing into: bible, commonplace book, cast, a screen style guide, and a one-minute opening with music (`op/`) and its outside review |
| `gallery/` | finished pictures from the first two programs |
| `sessions/`, `house/` | fpaint working files, so those pictures can be reopened |
| `site/build.py`, `index.html`, `hex.html` | the gallery: one tab for Fable's work, one for Hex |

The two paint programs are single-file Python scripts with inline dependencies; with
[`uv`](https://docs.astral.sh/uv/) installed they run as they are. `backlot` is a package:
`uv sync` once, then `uv run python <script>`. The 3D work needs Blender on the PATH.

## Publishing a new picture

Every file in the repository is served at
`https://eleanor-lockhart.github.io/fablepaint/<path in the repository>`, so a pushed file
already has a link. To show it on the gallery page as well, add a line to `SECTIONS` in
`site/build.py`, then:

```
./site/build.py && git add -A && git commit -m "Add <picture>" && git push
```

Pages rebuilds in about a minute. `studio/sessions/` is deliberately not in the repository
(several gigabytes of working layers).

## Third-party material

The reference prints and photographs in `styles/lit-window/refs/` were used for study and are the work
of others, under the licences listed in `styles/lit-window/refs/SOURCES.md` (public domain, CC0,
CC BY and CC BY-SA, from Wikimedia Commons). `font8x8.hex` is the public-domain 8x8 ROM font.
