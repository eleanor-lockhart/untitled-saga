# One person, four sets of clothes, one picture

Run from the repository root. Pictures go to `out/designs2/`. Add `--small` for a quick half-size look in `out/designs2/wip/anarchist/`.

| | the idea | its weakest point | command |
|---|---|---|---|
| 1 | The straight answer: the respirator, a cropped grey work jacket with one orange sleeve, wide mended trousers, a hand in a pocket. | The orange grille reads as a small heater or gritted teeth. Short jacket and wide trousers make the legs look very long. | `uv run python saga/designs/round2/anarchist/versions.py 1` |
| 2 | The softest: one round white shell with one wide window, so there is a face; a big orange scarf, a loose smock, one arm held across the body. | The scarf's lower edge sinks into the smock and ends in a torn shape, like a bib. The held arm reads as a stomach ache. | `uv run python saga/designs/round2/anarchist/versions.py 2` |
| 3 | The most defiant: chin up, hands at the hips, an orange jacket taken off and tied round the waist by its sleeves. | The tied jacket falls into separate pieces and reads as a loincloth or an apron. | `uv run python saga/designs/round2/anarchist/versions.py 3` |
| 4 | A coat that was somebody else's first: orange, too big, worn open, cuffs turned back, one dull reflecting band. | The free hand is a pale lump half behind the coat, and the far sleeve in the head picture breaks into dark cracks. | `uv run python saga/designs/round2/anarchist/versions.py 4` |
| 5 | The coat from 4, sitting in a round window: a curled back, hands folded round a knee, one lit eye turned to one star. | The folded hands are a white lump with no fingers, and the near leg is hard to follow below the knee. | `uv run python saga/designs/round2/anarchist/window.py` |

## At 200 pixels wide

- Skull: still faintly there in the standing figures of 1, 3 and 4 (pale brow, dark lenses, dark jaw). Gone in the big heads, where there are eyes. Not in 2.
- Plague doctor: not in 1 to 4. In 5 the snout seen from the side is a little like a beak.
- Soldier: none of the five. 1 and 3 are nearer a diver, 2 a racing driver, 4 and 5 somebody in working clothes.

## Left undone

- The grille: taller than wide, with fewer and shorter slots, would stop it being a mouth.
- The yellow on the grilles, most in 2, is register F used as a highlight. The rule keeps F for one small lamp.
- The scarf is hung after the other clothes and rests on the body, not on them. In 2 and 3 it should rest on the cloth.
- The reading by somebody new was not a clean one: the reader had been given some background. Do it again before relying on it.

## The files

`figure.py` the body and its poses, `garments.py` the patterns, `cloth.py` sews and hangs them, `mask.py` the masks, `light.py` the light and the engraved line, `people.py` puts a person together, `versions.py` 1 to 4, `window.py` 5. `look.py` shows a version in plain grey (`look.py versions:FOUR 30 -60`), `clear.py` checks that the arms clear the body, `pilot_body.py` is a changed copy of `saga/designs/pilot/body.py`.
