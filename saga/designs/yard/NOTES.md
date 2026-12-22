# The yard: four ships

One planet (`planet.py`), one yard (`kit.py`), four ships (`ships.py`), four cameras (`plates.py`). All in metres. A 1920 x 1080 plate takes about 13 seconds.

    uv run python saga/designs/yard/plates.py 1 2 3 4            # out/designs/yard_1.png .. yard_4.png  (--small, --mid write yard_N_test.png)
    saga/designs/yard/go.sh --full                               # all four at once, and out/designs/yard_sheet.png with each at 200 px

| | idea | weakest | function |
|---|---|---|---|
| 1 | **The Elevator.** A prairie grain elevator, 176 m from hoppers to ridge, standing at the end of the pier with a queue of containers at its foot | A building first and a ship second; only the feet hanging in black say it leaves, and the picture is still | `elevator(x, y, z)` |
| 2 | **The Train.** 44 hexagonal collars round a bare spine, coming round a bend behind an old tug | The face is toy-like next to the train, and the hexagons are hidden by their own cargo | `train(s, l, z, n)`, or `tug` and `cob` |
| 3 | **The Shuttle.** A loom shuttle 244 m long, banked to show its open belly | A canoe or a boat unless you weave; nothing shows how it moves | `shuttle(x, y, z)` |
| 4 | **The Lamp-bearer.** A lorry-faced hull slung in three hoops, its lamp on a jib in front | The hoops can be taken for wheels, and their bottoms tangle with the stacks behind | `lampbearer(x, y, z)` |

To reuse one: call the function in your own scene in the ship's own axes, and take `RAMP`, `OWN` and `CAP` from `kit.py` for its materials. `plates.turn(yaw, pitch, roll)` gives the axes.

- The planet's far side of the sun line is night in every picture; its sun is set lower than the yard's, so that the line falls inside the frame.
- F: the office window in 1 to 3. In 4 it is the lamp, and the office is dark.
- `plates.hard_sun` is `burin.trace` with the soft shadow edge switched off for the sun. The soft edge darkens anything behind a repeated stack.
- Two cold readings (readers not fully cold: their context held the brief's outline). The first saw a desert at thumbnail size, a canoe on sand, and an elevator standing on the ground.
  Since then: storms with shadows, small cloud, wooded creeks, limb and black sky under the piers, struts splayed instead of spokes. The second still found the elevator planted on the fields;
  its feet were then moved out over black, the shuttle given a pilot's blister, and the lamp's rings broken. Nobody has read the pictures since those last three changes.
- Moving the ground: `SKY="du dv"` in front of `plates.py` slides the planet under the yard. Each picture is a different moment of the same orbit, and the cranes travel on their rails.
- `crop.py k x y w h` cuts a piece of a finished plate at twice the size.
