# Draft 2: what changes, and nothing else

Her words are at the end of `WORDS.md`; read them first. She likes the film ("really good") and kept every one of the nine ideas. So: this is one more pass on two scenes and four props. Every shot not named here stays as it is, to the pixel.

## 1. The guns (`common/arms.py`: ONE model each, used by every shot)
"slightly more Mass Effect / Halo and a bit less 1950s ray guns". What that means in shapes, not in names (copy no actual gun from either):
- **Mass is in the body, not in a needle.** Closed, chunky, faceted housings: big flat planes meeting at bevels, a slab-sided receiver that runs over the hand, a short square muzzle. No open rings, no bulbs, no flared horn, no thin rods.
- **Made of plates with gaps between them**; one narrow strip of light in a gap (ion C, plasma E) tells which it is and whether it is awake. The light is IN the gun, never round it.
- **They open.** Awake = plates slide apart a few millimetres and the strip shows; asleep = shut. The rifle folds to a flat brick the length of a forearm and unfolds in clicks: stock back, barrel forward in two square stages, sight up.
- Ion pistol: long, low, precise, square. Plasma pistol: short, fat, heavy in front, a vent. The two must be told apart as black shapes at 60 pixels.
- "Slightly" and "a bit": still engraved, still worn, a scratch and a chipped edge; they belong to this film. The baton keeps its idea; make its handle match the family.
- Interfaces (`ion(x,y,z,lit)` and so on, sizes, where the grip and the muzzle are) stay the same, so that O7, W2, G6 and every hand still fit.

## 2. The hiding place (after F6, before F7)
What a stranger must be able to say: *she goes where nobody goes, makes sure nobody is looking, finds one plate among many that has her mark, and behind it is a hidden bag of weapons which she checks and puts on.*
**The place is one model** (`common/niche.py`, figure's builder writes it FIRST; things and faces use it): a dead side passage, unlit, narrow, pipes; one long wall of identical square plates, four screws each, in rows. One of them, at her chest's height, has a small **epsilon scratched in one corner** (the sign on her tablet in O1). Light: one warm lamp far behind her at the mouth of the passage; everything else is what she brings.
- **H1** 6.0 figure. Wide, still, patient. The bright corridor crosses at the far end; she turns out of it into the dark towards us, magnet steps, glint, glint. Stops. Looks back over her shoulder: a shadow of somebody goes by in the lit corridor, and is gone (`shadow_by`). She comes on.
- **H2** 5.0 figure. Nearer, from the side, along the wall of plates: many, all alike. Her fingertips travel over them without quite touching, plate after plate, pass one, stop, come back (`finds_mark`). The scratch catches the light. Her head tilts.
- **W1** 5.5 things. As it was (the field lines are liked), but it is THIS plate: its neighbours are in the picture, the scratched epsilon is on it, and when it slides away there is a real hole behind, with depth, and in it dark shapes strapped down.
- **F16** 4.0 faces. From inside the hole, looking out at her. The opening frames her; the strapped guns are black shapes at the bottom of the picture. The plate leaves, light from behind her; her eyes go over them one, two, three, four; and her face, which has been acting all day, rests. Not a smile. At home.
- **W2** 15.0 things. The four checks, slower and somewhere: the hole and the wall are behind her hands, straps float loose. Each gun comes OUT of the hole to her palm (no reaching for it), wakes, is looked at, sleeps, and waits in the air. **The ion pistol gets longest: it comes apart in the air into its plates, hangs open like a drawing of itself, she turns one piece with a finger, blows/wipes it, and it closes round her hand.** That is the breath the scene lacked, and it plants the gun of O7. Then plasma, rifle (clicks), baton last (it lights the plates of the wall and the hole).
- F7, O4 stay as they are.
- **H3** 4.0 figure. After O4. Same place as H2: the ion pistol goes into the open holster on her thigh, seen clearly (it is where O7 takes it from); plasma and folded rifle go back in the hole; the plate comes home by itself, four screws turn; she is already walking away. The wall is a wall again.

## 3. The fight (G5 is replaced by four shots; then F12, O7, G6, G7)
What was wrong: one camera, side-on, same distance, all through; and no reason why the navigator wins. **The reason: the magnets.** Alison stands by her heels (O2, G1 taught it). The navigator is thirty years in space: she kicks the heel, the magnet lets go, and Alison has nothing to push against while the navigator still has a floor.
- **G5** 4.0. Over the navigator's shoulder, low. Alison's hand behind her back; the baton lights there first, so we see its light on the wall before we see it (`baton2`). The navigator's open palms come up. Alison comes: two hard steps, and the swing (`swing`) comes AT us.
- **G8** 3.5. Close, from the other side, three-quarter: the wrist is caught (`caught`), the baton stops a hand from the navigator's face and lights both. They strain. Hold. Her eyes go DOWN to Alison's heels.
- **G9** 4.5. Low, at the floor: the heel, its light on; the navigator's boot knocks it sideways, the light goes out (`magnet_off`), Alison's feet leave the floor. Then wide: rooted, the navigator turns her round by the wrist in one big arc, feet out, like a hammer thrower; the baton comes loose at the top of it (`baton_loose`), goes through the skin of light, rings (`baton_gone`).
- **G10** 5.5. From behind the panel's side: Alison comes backwards at us, hits it (`thrown`), lamps break and go out round her. She hangs there. Far off the navigator, breathing. She does not follow. She looks at the inhaler, at her, and **holds out her open hand** (`offers`). It is held long enough to be believed.
- **F12** the same. **O7** the same action, new gun. **G6** 6.5: not side-on throughout. First from behind Alison's shoulder at the hip: the gun, and small behind it the open hand. Then alongside the bolt, tags moving out of its way. Then the hit and the way back; end so that G7 joins as before.
Fight rules: every blow has a before, a held extreme and an after; silhouettes read as black shapes; the skin of light is always on the navigator's side and the panel on Alison's; never cross that line without a shot that carries us over; one camera, one idea.

## Time
Clock is set (`clock.py`, mine). If a shot needs more or less, say so, do not change it.

## 4. Added by Claude as co-author (she asked for it), after the plan above
- **F17** 3.0 faces, after O4. What the inhaler IS. The one stranger never understood it, because it is never seen near a mouth. She brings it to her lips; eyes close; her thumb is on it (`at_lips`). We wait for the breath. Eyes open. She does not (`refuses`), and it goes down out of the picture, slowly, against her will. Without words: she needs it, it would cost her something, not now.
- **W3** 3.0 things, after F17. From inside the hole, close. Plasma pistol and folded rifle are back under their straps. Her hand comes in with **the blank tag** the navigator gave her, lets it go in the middle, and it hangs there turning, small and bright (`tag_left`); two fingers come back as if to take it, and do not. The plate slides over (`plate_home`): the light narrows on the tag, and it is black. She puts the gift where she keeps the only things that are hers. Hidden, or treasured: not to be decided.
- **H3** therefore begins with the plate shut: four screws turn home by themselves; the ion pistol goes into the open holster on her thigh, clearly (`holster`); she walks away up the passage. The wall is a wall again.
- **M4: the baton went out of the ship in the fight, so she cannot have it.** Behind her back is the ion pistol; its plates slide open and its strip lights, C, where the baton lit (`baton_glow` keeps its name). The two tags of light in the glass stay exactly as they are: Ellie kept them. The rifle stays in the wall, for later.
- S5, A1: nothing. It ends right.
