"""The one clock of a film. Its clock.py holds three tables and ends with  globals().update(wind(SHOTS, CUT, CUES));  after that every picture and every sound asks it for the time, and nobody writes a time anywhere else.

    SHOTS  (id, seconds, folder, what the viewer knows at the end of it)     a shot is a function in <folder>/film.py, counted from its own second 0
    CUT    (id, from, to)                    which pieces of which shots, in what order. None: from its beginning, to its end. A shot may be longer than what is used of it, be left and come back to, or be seen twice
    CUES   name: (id, second of the shot)    everything that happens. If an event has to move, move it here: picture and sound move together

What the film's clock then offers:
    cue(name) -> seconds into its own shot         cue_T(name) -> second of the film
    T(id, t) -> second of the film at which second t of the shot is seen (its first use; if t is never seen, the next piece of that shot after t)
    at(id) -> second of the film at which second 0 of the shot is, or would be       uses(id) -> its rows of the cut       shot_at(x) -> (shot, second of the shot)
    ID  LEN[id]  OWNER[id]  KNOWS[id]  FPS  TOTAL      SEGS: the cut, rows of (shot, from, to, second of the film, name); a shot used in pieces is named A.1, A.2"""
def wind(SHOTS, CUT, CUES, FPS=24):
    ID = [s[0] for s in SHOTS]; LEN = {s[0]: float(s[1]) for s in SHOTS}; OWNER = {s[0]: s[2] for s in SHOTS}; KNOWS = {s[0]: s[3] for s in SHOTS}; wrong = [f'{i} is in SHOTS twice' for i in set(ID) if ID.count(i) > 1]
    wrong += [f'CUT uses {i}, which is not in SHOTS' for i, *_ in CUT if i not in LEN] + [f'the cue {n} is {t} s into {i}, which ' + (f'lasts {LEN[i]} s' if i in LEN else 'is not in SHOTS') for n, (i, t) in CUES.items() if i not in LEN or not 0 <= t <= LEN[i]]
    wrong += [f'CUT asks for {i} from {a} to {b}, and it lasts {LEN[i]} s' for i, a, b in CUT if i in LEN and not 0 <= (a or 0) < (LEN[i] if b is None else b) <= LEN[i] + 1e-6]
    wrong += [f'nobody has said what the viewer knows at the end of {i}' for i in ID if not str(KNOWS[i]).strip()]
    if wrong: raise SystemExit('The clock is wrong:\n  ' + '\n  '.join(wrong))
    SEGS, n, seen = [], 0, {}
    for i, a, b in CUT:
        a, b = round((a or 0.) * FPS), round((LEN[i] if b is None else b) * FPS); seen[i] = seen.get(i, 0) + 1
        SEGS.append((i, a / FPS, b / FPS, n / FPS, f'{i}.{seen[i]}' if sum(c[0] == i for c in CUT) > 1 else i)); n += b - a
    TOTAL = n / FPS
    def uses(i): return [s for s in SEGS if s[0] == i]
    def at(i): s = uses(i)[0]; return s[3] - s[1]
    def T(i, t):
        u = uses(i)
        for _, a, b, x, _ in u:
            if a - 1e-6 <= t < b - 1e-6: return x + t - a
        later = [x for _, a, b, x, _ in u if a > t]; return min(later) if later else u[-1][3] + u[-1][2] - u[-1][1]
    def shot_at(x):
        for i, a, b, s, _ in SEGS:
            if x < s + b - a - 1e-9: return i, a + x - s
        return SEGS[-1][0], SEGS[-1][2]
    def cue(name): return CUES[name][1]
    def cue_T(name): return T(*CUES[name])
    return dict(ID=ID, LEN=LEN, OWNER=OWNER, KNOWS=KNOWS, FPS=FPS, SEGS=SEGS, TOTAL=TOTAL, uses=uses, at=at, T=T, shot_at=shot_at, cue=cue, cue_T=cue_T)
