# The cargo field, and the tug that works it

How the work is done when nothing falls, which is where the shapes come from:

- **What holds a container still?** Nothing. It was left there. Things on one orbit, one behind another, stay as they were left, so the field is rows and each row is an orbit. A slack line at most, and a slack line does not hang: it wanders.
- **How do you find one?** By family and by lamp. Every container has orange discs that answer a light from much farther off than its paint does.
- **How do you take it?** The standard is not a box, it is an axle: a post and a disc at each end of the long axis, 13.8 m disc to disc. Whatever is between them can be any shape. Two hands close behind the discs.
- **What does a tug need?** To push through the middle of its load, so the load rides in front, on two fenders. To see its hands, so the head stands above the load and leans over it. Brakes that miss the cargo, so they ride high, wide and toed out. One lamp.
- **What is a gantry for?** To push against and to stop things with. Push one way and you go the other, so its beam works in pairs, one container each way. It clamps round the train; it stands on nothing.

Pictures in `out/designs2/`. From the repo root:

    uv run python saga/designs/round2/field/plates.py 1 2 3 4          # field_1.png .. field_4.png (--small, --mid: only a test in wip/field, and it at 200 px)
    uv run python saga/designs/round2/field/loop.py loop 18            # field_loop.mp4; prints how it closes. About three minutes
    uv run python saga/designs/round2/field/loop.py still              # field_loop.png (BEST=frame). Also: look frame [w], strip first step n [w]
    uv run python saga/designs/round2/field/flash.py                   # swings of brightness in the finished loop
    uv run python saga/designs/round2/field/sheet.py                   # the parts: six families, the tug from six sides, gantry and engine

| | the idea | weakest |
|---|---|---|
| 1 | sixteen rows going over the edge of a dim planet, a lane left between them, one tug with its lamp on one container | the planet is a violet haze, not dry gold: nearly all its orange is off the edge of the picture. The left half is an even scatter with nothing to rest on |
| 2 | the taking: both hands shut behind the discs, somebody in the left window, the row above with a gap in it | it is sunlit and handsome and says little about the dark; the lamp hardly matters here. The tug's flank is one plain dark plane |
| 3 | a train being made up, slantwise: a cab at its head, two beams clamped round it at two angles, the tug bringing in a bundle of pipe | the tail of the train is a thicket where bare lattice, collars and the second beam overlap; and the right third is empty |
| 4 | where a tug sleeps: in the row, in the slot of the one it took away, on its side, with its lamp left on | on its side and arms adrift, the tug takes a moment to read; the rays are still a little like wires tying the cage to the lamp |
| loop | going down the lane, taking each container up with the lamp, following it, and crossing the dark to the next | nothing answers: it looks, and goes on. Containers that pass behind the tug muddy its lower edge for a second or so |

## To reuse

- `tug.py`: `tug(x, y, z)` -> (distance, material), and `tug_pose` with arms and lamp to move. Its docstring has length, axes, `LAMP`, `LOAD`.
- `kit.py`: `cargo(kind, x, y, z, seed)`, kinds `DRUM TANKS POD SLAB NET PIPES`; `gantry`, `spine`, `engine`. All metres, all (distance, material); `RAMPS` has the registers.
- `kit.thing(kind, at, axes, numbers)` makes one floating thing and `kit.draw(things, cam, lights, W, H, ...)` prints a list of them. Each is searched for only in its own window of the page, so two thousand far containers cost little.
  Axes are trued up in `thing`: a far object whose axes are a degree out is missed altogether.
- `kit.held(tug_at, tug_axes, kind, seed)` puts a container in the hands; `kit.aim_angles` turns the lamp to a point; `kit.line` is a mooring line with no weight.
- Light: the sun is capped below the last step of coloured paint; what the kept lamp adds is cut last, in F. `lines_from` is the size in pixels under which a thing loses its lines.
- The loop closes because everything depends on (which container) minus (phase): after one loop each stands where the next one stood.

## The one outside reading

A reader was shown the four pictures and six frames of the loop. It was **not cold**: it had been told about a tug and containers before it looked, so what it recognised proves little. What it disliked is still worth having, and was acted on:
the planet in 1 was a whole small disc with the rows running into it (sperm and an egg, an eyeball), so now it is only an edge and the rows go over it; the lamp's pool in 2 was hard-edged, like a sticker; 3 had three beams in a tangle, one lost in
shadow; the tug in 4 had its arms folded over itself, a pile of boxes; the rays ran on over the thing they lit. Nobody has read the pictures since.
