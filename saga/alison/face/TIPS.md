# Face tips (22 Dec 2026, second version)

**[R]** I opened the page or paper (web pages came through a summariser, so check a number at the link before you lean on it). **[S]** search summary only. **[I]** our inference: test it. H = full head height, chin to crown.

## 1. Do these first
1. **Light the face from a simple smooth head, not from the detailed surface.** One clean edge between light and dark. A Claude-made SDF cartoon does this [R] [higgsfield](https://higgsfield.ai/@higgsfield.studio/blogs/from-code-to-cartoon-how-claude-built-a-3-minute-film). Guilty Gear Xrd gives faces their own light and hand-tunes the shadows [R] [game.watch](https://game.watch.impress.co.jp/docs/news/20150307_691725.html).
2. **Build the jaw as a clipped block behind the mouth, never as an ellipsoid** (balloon face). Judge in grey clay from front, profile, three-quarter and below, with an 85 to 95 mm lens. If it is wrong, fix the mass, not the planes [R] [Scenario sculpting skill](https://github.com/scenario-labs/skills/blob/main/skills/dcc/blender/scenario-blender-sculpting/SKILL.md): the best guide found; table of parts in its `references/procedures.md`.
3. **Upper lid covers the top of the iris:** it rests 1 to 2 mm below the iris edge [R] [EyeWiki](https://eyewiki.org/Upper_Eyelid_Retraction). White above the iris reads as fear or madness [R] [Nexus](https://nexusstudios.com/insight/the-eyes-have-it-how-animators-open-the-window-to-the-soul/). No white below at rest [R] Scenario notes (`references/expert-notes.md` beside the skill in tip 2).
4. **Neutral is symmetric with LEVEL brows; expressions go on top.** Inner ends low read as villain, outer ends low as worried. Find proportion faults in the expressions, repair them in the neutral [R] same place, `critique.md`.
5. **Make expressions big enough:** mouth corner moves 1/8 of the mouth width (about 0.03 H); 1/30 cannot be seen [R] same skill.

## 2. Age, measured
Korean women, mm; "about 50" = ages 40-59 (n=56), young = 20-39 (n=48, mean 26). Neither character is from this sample: use the CHANGE, not the size [R] [PMC7875215](https://pmc.ncbi.nlm.nih.gov/articles/PMC7875215).

| | young | 40-59 | change |
|---|---|---|---|
| philtrum | 12.9 | 15.2 | **+17%** |
| eye opening, height | 9.2 | 8.0 | **-13%** (disputed, tip 7) |
| lower face, nose base to chin | 62.6 | 65.4 | +4% |
| lower red lip | 9.6 | 9.1 | -5% |
| mouth width | 44.5 | 45.9 | +3% |
| nose width / height | 39.6 / 51.9 | 40.5 / 51.3 | +2% / -1% |

6. Lengthen the philtrum, not the nose.
7. **Brows do not sink with age: they rise a little,** and so does the lid crease; the lower lid sags about 0.5 mm in women by 85. This study (320 people) found NO significant drop of the upper lid, against the table above, so close the older eye only a little. Eye width peaks between 25 and 45 [R] [van den Bosch 1999](https://repub.eur.nl/pub/9118/10365046.pdf).
8. **Contrast is age.** Eyes, lips and brows that stand out from the skin look younger: the high-contrast copy was picked as younger on 79% of trials, about 80% for South African faces [R] [Frontiers 2017](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2017.01208/full). Young: clear lash line, brow and lip. Older: closer tones [I].
9. **Any fold from nose to mouth ages a face:** none on the young one [R] Scenario notes. In Black women wrinkles come late (late fifth or sixth decade); first signs named are that fold and forehead lines [R] [JDD](https://jddonline.com/articles/dermatology/S1545961617S0077X). For her, whatever her ancestry: soft fold, few lines, crow's feet only in the laugh [I].
10. Young and female: rounded jaw corners, narrow chin, eye line at 0.5 H (not higher) [R] Scenario notes.
11. In a face 150 px high, the philtrum change is under 2 px. At 320 wide, age must come from contrast, fold, cheek and jaw shape, and hair [I].

## 3. Starting numbers for a head (stylised, fractions of H)
All [R] Scenario skill. Head width H/1.5. Eyeball radius 0.064; socket 1.1 x that (wider makes eye bags). Lid shell 0.012 thick, never past the eye's middle (sealed pocket). Upper lid edge **21 degrees above eye centre; 19 relaxed; 14 sleepy**; lower edge 26 below. Outer corner about 8 degrees higher. Nose base halfway from brow to chin; lips part a third of the way from nose base to chin; mouth corners under the eye centres, and the mouth wraps round the head.
Blends: big masses 0.08 to 0.15, plane cuts 0.02 to 0.03, lids 0.012.

12. **smin:** the quadratic one; k is the blend width in real distance; it never overestimates distance; it is not associative, so keep one order of joining for both women [R] [iq](https://iquilezles.org/articles/smin/).
13. Quilez's first face (ellipsoids, cones, curves) was modelled to the camera and "doesn't look that good from other angles"; his whole Selfie Girl picture is 32 primitives [R] [iq](https://iquilezles.org/articles/raymarchingdf/). Ours turn: check at 0, 30, 60 and 90 degrees [I].
14. Brow, cheek and squint as soft bumps masked off near the eye opening, so they never cut into it; eyeballs separate, lids on their own hinge [R] [keep-warm chick.py](https://raw.githubusercontent.com/awesomeguy2323/keep-warm/main/src/chick.py). (A bird.) Its bug: a shape moved the skin but not the eyes, and the face slid off.

## 4. The six faces
Action units: [R] [Wikipedia, FACS](https://en.wikipedia.org/wiki/Facial_Action_Coding_System).
- **Real smile, 6+12:** corners up, cheeks up, lower lid pushed up by the cheek.
- **Polite smile, 12 only:** cheek and lower lid at zero.
- **Afraid, 1+2+4+5+7+20+26:** whole brow up AND drawn together, upper lid up, lower lid tight, mouth stretched sideways, jaw slightly down. Without 4, 7 and 20 it is surprise (1+2+5+26).
- **Absent, 41 (lid droop):** both upper lids at 14 to 16 degrees, level; no brow, no lower lid [I].
- **Empty, not sly:** drop the highlight and flatten the iris: anime "empty eyes" have no pupil and no reflection [S] [animeoutline](https://www.animeoutline.com/drawing-anime-and-manga-eyes-to-show-personality/). Sly comes from narrowed lids, a side glance with the head turned away, low inner brows or one corner higher: set all four to zero. Lids at rest height, eyes and head facing the same way, eyes parallel (aimed far behind the person) [I].
- **Just decided:** no source. Try: blink, gaze locks on a point, lower lid firms a little, lips close, then stillness [I].

## 5. Timing (frames at 24 fps)
15. **Blink 6 to 7 frames, shut fast, open slowly.** Viewers rated 0.23 and 0.30 s best, 0.37 and 0.43 worse; uneven easing beat even; fully closed beat half closed [R] [Disney](https://la.disneyresearch.com/wp-content/uploads/Modeling-and-Animating-Eye-Blinks-Paper.pdf). Split: 2 down, 1 shut, 4 up [I].
16. **Eyes lead the head by 2 to 3 frames** (100 ms). Beyond 30 degrees people more often lead with the head, so keep the turn at or under 30. Head slow: about 50 degrees/s at most for a 24 degree turn; eyes up to 500 [R] [Andrist](https://pages.cs.wisc.edu/~bilge/pubs/2012/ICMI12-W-Andrist.pdf). Eyes land in 1 to 3 frames [I].
17. **Real smile: 22 frames on, 71 held, 26 off. Posed: 14, 44, 16** [R] [Frontiers 2018](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2018.00202/full).
18. **Lids follow the gaze up and down:** upper 0.35 of eye pitch, lower 0.21, fading out inside the blink [R] [keep-warm anim.py](https://raw.githubusercontent.com/awesomeguy2323/keep-warm/main/src/anim.py).
19. **Change the face behind a blink, never by a crossfade;** no blink on a cut [R] [cinecode](https://raw.githubusercontent.com/zakariaf/cinecode/main/docs/cast.md), [anime-cel](https://github.com/edenfunf/reelmimic/blob/main/.claude/skills/anime-cel/SKILL.md). Exception: the smile that dies must be SEEN dying [I].

## 6. Few tones, engraved
20. Face shadows as few and simple as possible; keep the one under the chin and a small one under the nose [R] [Big Time Attic](https://bigtimeattic.blogspot.com/2007/02/tips-and-tricks-spotting-black-areas.html).
21. Engraved lines can follow a rough CYLINDER fitted to the head, not every bump [R, abstract] [arXiv 2008.05336](https://arxiv.org/abs/2008.05336). Old portrait engravers used dots for faces [R] [Wikipedia](https://en.wikipedia.org/wiki/Stipple_engraving): try dots, not hatching, where the cheek turns [I].
22. Draw lids first, iris after: easier to aim the gaze. One bad line on eye or mouth kills the expression [R] [Jesse Hamm](https://www.comic-con.org/toucan/carousel-023-inking-tips/).

## 7. Found nothing, or could not open
- **No first-hand account of a convincing, acting HUMAN face made only in code by a recent model.** Makers say faces are the weak point: face rigs "come out rougher and need more rounds" [R] [higgsfield](https://higgsfield.ai/@higgsfield.studio/blogs/bring-a-zombie-hand-to-life-with-fable-5-2-blender). The three awesome-lists (read in part), HOUNDKEEPER, animation-studio and reelmakeeasy have no face craft.
- Selfie Girl's code and video, and the Xrd slides: not opened. Nothing found on drugged eyes, or on noir artists' rules for women's faces.
