# The face as a net (`mesh`). PRIVATE

**How it is made.** `facenet.py`: 23 rings, crown to shoulder (a front, a side and a back point each, in mm), are the head. Named landmarks (nose, lids, lips, cheeks, brows; one half written, the other mirrored) are points the skin must pass through; a thin-plate spline fills the rest. Its weights are solved once at import, so a pose is one matrix product. Eyes and mouth are holes in the net, cut pixel by pixel; eyeballs are separate and the lids slide over them. `raster` is our own depth buffer, used again from the lamp for the shadow map; `shade` makes M, T, F, K for `burin.engrave`. Lines are the net's own v (round the head), so they move with the skin.
`act.py`: the persons (`YOUNG`, `OLDER`: numbers only), the expressions (named offsets of landmarks), folds, make-up, hair, ear. The proportions were written from general knowledge of anthropometry, not measured from a source; `../TIPS.md` was read and used for lids, timing and age.

**The young woman's design began in two generated pictures** that Ellie chose (`out/wall/08-alison_p03.jpg`, `_p04.jpg`). They were looked at. Nothing was traced, pasted or loaded.

**How to call it** (from this folder on `sys.path`)

    from act import Face, YOUNG, OLDER, pose
    f = Face(YOUNG)                                     # seconds, once
    rgb = f.shot(640, 640, pose(gaze=(0, 1250, 0), yaw=-20, corner=(.5, .4), lid=.9))      # about 0.4 s or less a frame
    M, V, T, Z = f.shot(..., raw=True)                  # to put her in another picture

She faces +y; mm; the camera is at `eye`. A pair is (picture left, picture right). `pose.__doc__` lists every number: gaze, lid, wide, lidlow, browin, browout, knit, cheek, corner, stretch, part, jaw, press, pout, yaw, pitch, roll, drift, pupil, spark, body, lift (weightless hair), lag (hair behind the head). A new person: copy a dict and change it; `move` and `points` shift landmarks, `folds` age her.
`six.py` makes the sheets, `turn.py` the clips (`turn.py TAG` a strip), `sides.py` the profile test, `flip.py` upside down, `motion.py` consecutive frames. `t.sh` puts the memory cap on.

**What was learned.** Light from a smoothed head (`smooth`) with only a little of the true surface in it: this did most for youth. Brow inner ends decide the word, even in a smile. Larger eyes than life (`ES` 1.2). A tone that is flat for most of its range (`G`, third number) keeps lines off the skin.

**What it cannot do**
- No speech: the mouth opens, spreads and presses, but no lip shapes; one strip of upper teeth, no tongue.
- Hair is one shell. `lift` floats the ends, it is not strands; the older woman's cloud does not move.
- She has only the ear on her right; the older woman has none (hidden).
- `YOUNG` and `OLDER` share one eye size. A very different skull needs new rings.
- Register 13 is the nearest thing to crimson, and it is pink. Skin has no warm register between 10 and 15, so her light is not warm as the brief asks.
- Clothes are a plain collar. The clips' motion was judged only from frames and numbers.
