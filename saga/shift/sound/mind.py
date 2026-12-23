"""What comes back: the flash-cuts, and the vision on the derelict. All of it is on the desk's upper layer. While it sounds, the present (the breath, the ventilator, the stars) is not there; it is cut off, and it comes back dead.
A flash is heard before it is seen, by 3 to 10 frames, and it is over the moment the picture is.

One hum, and it is the same one every time, to the sample: M1, M3, the mother at the searchlight, and the lamp in D6. No flash is long enough to hear where it goes: from A it goes up to D, which is what the hello does."""
from base import *
HUM_ = K.hum(3.5, HUM, 5, to=((1.62, 62),)); SEAT = K.seat_mask(); BLOW = K.blow(); STAMP = K.stamp(3); CLACK = K.lamps_on(4)
AFTER = 4 * FR                                          # the lamps come on this long after the stamp: in M5, and tiny in W1, where nobody can know what it is
LEAD = {'M1.1': Q('lids'), 'M2.1': on('M2.1') - 6 * FR, 'M3': on('M3') - 8 * FR, 'M4': on('M4') - 5 * FR, 'M5': on('M5') - 3 * FR, 'M2.2': on('M2.2') - 4 * FR, 'M6': on('M6') - 5 * FR, 'V2.2': on('V2.2') - 6 * FR, 'M1.2': on('M1.2'), 'P1': on('P1') - 8 * FR}     # where each is heard first
SHUT, DEAD = found('F4', 15.72), found('F7', 22.0)      # her hood is home; what was looking at her goes out
AIMED = within('P4', .85)                               # P4: the great lamp swings down on its pivot from `her_handle`, and here it stops dead (mind, her_lamp.py: drawn on twos, it is there on the frame of .833)
TIP = ((-.45, 14.5), (-.03, 12.), (.06, 9.), (.22, -5.), (.36, -13.6), (.43, -15.2), (.52, -13.6), (.60, -14.))       # her_lamp.tip: from `her_handle`, how far its beam is up, degrees
STEP = .5                                               # the row of seven: a step every half second, and the last of them is `row_stops` (vision, P3, BEAT: the same)
def gone():
    """(from, to): the stretches of the film in which the present is not there"""
    return [(LEAD['M1.1'], off('M1.1')), (LEAD['M2.1'], off('M2.1')), (LEAD['M3'], off('M3')), (LEAD['M4'], off('M5')), (LEAD['M2.2'], off('M2.2')), (LEAD['M6'], off('M6')), (LEAD['V2.2'], off('V2.2')), (LEAD['M1.2'], off('M1.2')), (LEAD['P1'], on('D6.5'))]
def wind(T0, T1, seed=16):
    """the wind of Found"""
    n = N(T1 - T0); t = np.arange(n) / SR; V.rng = np.random.default_rng(seed); a, b, c = V.bp(V.nz(n), 180, 700), V.bp(V.nz(n), 900, 1500), V.bp(V.nz(n), 180, 700); s = .6 + .4 * np.sin(TAU * t / 7.3); w = a * s + .35 * b * (.5 + .5 * np.sin(TAU * t / 4.9 + 1)) ** 2; return np.c_[w, .6 * w + .55 * c * s]
def bell(d=3.2): return V.glass(62, d) + .30 * V.glass(68, d) + .12 * V.glass(74, d)                  # hers, close: as in V3
def flashes():
    with D.above():
        # M1. The lids come down and it is already there: a hum. She breathes in; the mask goes on; from there it is all heard through rubber, and the first breath anybody takes in this film is taken by a child, close
        a, b, m = LEAD['M1.1'], off('M1.1'), Q('mask_on'); put('notes', to(loud(HUM_, -22.5, 'room', -14), a, b, .012), a, 0, 0, None, 0, 'M1, before it is seen: somebody humming with their mouth shut, an A, two rooms away', 'lids', False)
        x = breath(2.6, .55, 31, soft=.6, shift=.86, ticks=.4, sigh=.3); T = m - .4 * 2.6 - .07; put('places', to(loud(x[N(a - T):], -28, 'room', -18), a, b, .05), a, 0, .1, None, 0, 'her breath, slower than theirs, through a mask', None, False)
        put('hits', SEAT, m, 0, 0, None, 0, 'the catch and the seat of a rubber mask: from here we are inside it', 'mask_on', top=-20); T = m + .10; put('breath', to(breath(1.5, .5, 77, shift=1.28, tight=.2, body=.3, shake=.15), T, b), T, 0, 0, None, 0, 'the first breath a child takes in it. The cut finishes it, thirty years later', None, False, top=-24)
        # M2. A glove coming down; one low hit; nothing
        a, b, g = LEAD['M2.1'], off('M2.1'), Q('glove'); put('places', to(K.leather(g - a, 3), a, g), a, 0, .2, None, 0, 'M2, before it is seen: leather', None, False, top=-26); put('hits', to(BLOW, g, b), g, 0, .1, None, 0, 'one low hit, a hand on a shoulder, and nothing after it', 'glove', top=-14)
        # M3. The same hum; and from the first frame there is an organ under it, on her notes. When the eyes open, the E flat
        a, b, e, c = LEAD['M3'], off('M3'), Q('red_eyes'), on('M3'); put('notes', to(loud(HUM_, -22.5, 'room', -14), a, b, .012), a, 0, 0, None, 0, 'M3, before it is seen: the hum again, the same one', None, False)
        x = V.pad([38, 50, 57], b - c, 'organ', a=.03, r=.004); x = x + st(mains(len(x), .15)) * .30 * line(len(x), (0, .5), (e - c, .7), (e - c + .15, 1.4))[:, None]; put('notes', x, c, 0, 0, None, 0, 'and under it, from the first frame, the organ and the mains hum. Hers is one of his notes', None, top=-22.5); put('notes', V.pad([63], b - e, 'organ', a=.012, r=.004), e, 0, 0, None, 0, 'two red slits: the E flat', 'red_eyes', top=-21)
        # M4. The organ, all of it, held. Then M5
        a, b, c = LEAD['M4'], LEAD['M5'], off('M5'); x = V.pad([38, 50, 57, 62, 63], b - a, 'organ', a=.004, r=.004); put('notes', to(loud(x + st(mains(len(x))) * .55, -14.5, 'nave', -8), a, b), a, 0, 0, None, 0, 'M4, before it is seen: the organ alone, held, a little louder than is polite', None)
        b = Q('host_lamps') - AFTER; put('hits', to(STAMP, b, c, .0005), b, 0, 0, None, 0, 'M5: the organ stops before the cut, and over the dark plain there is nothing. Then, before it is seen, ten thousand boots, once. It goes away from you like a wave, and what it leaves is the silence that they come back in', None, top=-11.); put('hits', to(CLACK, Q('host_lamps'), c, .0003), Q('host_lamps'), 0, 0, None, 0, 'and the shutters of ten thousand lamps', 'host_lamps', top=-17.5)
        # M2 again, in L3. It lands exactly where their second short one should be
        a, b, g = LEAD['M2.2'], off('M2.2'), Q('half_word') + C.GREET[1][0]; put('places', to(K.leather(.22, 7, .8), a, g), a, 0, .2, None, 0, 'M2 again: leather', None, False, top=-27); put('hits', to(BLOW[:N(.13)], g, b, .0008, .03), g, 0, .1, None, 0, 'and the same hit, shorter, on the very place where their second note should be', None, top=-15.5); put('places', to(K.leather(.20, 9, .5, .85), Q('glove_grips') - .05, b), Q('glove_grips') - .05, 0, .2, None, 0, 'it grips', 'glove_grips', False, top=-33)
        # M6. The organ, inside the glass
        a, b, s = LEAD['M6'], off('M6'), Q('suns'); x = K.in_glass(V.pad([38, 50, 57, 63], b - a, 'organ', a=.01, r=.004)); put('notes', to(x * line(len(x), (0, 0), (s - a, .55), (s - a + .18, 1), (b - a, .9))[:, None], a, b), a, 0, 0, None, 0, 'M6, before it is seen: the organ, inside the glass', 'suns', False, top=-24.5)
        for j, (k, p) in enumerate(((86, -.25), (87, .25))): put('notes', to(K.glint(k, 190 + j, .5), s + .05 * j, b), s + .05 * j, 0, p, None, 0, 'a disc slides across each lens' if j == 0 else None, None, False, top=-38)
        # H6. Her hand on her hood. All that running stops for half a second, and it is night, and there is a wind
        a, b, c = LEAD['V2.2'], off('V2.2'), on('V2.2'); put('places', to(wind(a, b + .1), a, b, .03), a, 0, 0, None, 0, 'V2 again, before it is seen: the wind of Kaledathela, where there was a rush of iron', None, False, top=-26); x = loud(V.harp(62, 2.) + .7 * V.harp(50, 2.), -23, 'nave', -2); put('notes', to(x, a + .04, b), a + .04, 0, 0, None, 0, 'her lamp is still lit: one note of it', None, False); x = loud(K.iron_down(22), -23, 'nave', -10)
        for T in (c + .05, b - .20): put('hits', to(x, T, b), T, 0, -.1, None, 0, 'her iron, coming down. Theirs is next' if T < c + .1 else None, None, False)
        # the crash: for ten frames there is only this
        T = within('M1.2', C.cue('mask_on')); put('hits', to(SEAT, T, off('M1.2')), T, 0, 0, None, 0, 'M1 again, in the middle of the crash: only the catch and the seat of the mask. Everything else is gone for ten frames', None, top=-19)
        # and once, tiny, before it can be understood (this one is in the present)
    T = Q('head_lifts') - .42; put('places', filt(STAMP, 170, 720), T, 0, .35, 'far', -8, 'very far off, once: something you could take for a door. It is M5', None, False, top=-34.5); put('places', filt(CLACK, 800, 2600), T + AFTER, 0, .35, 'far', -8, None, None, False, top=-42.5)
def vision():
    """Found, told again in twenty seconds, and what it did not tell. When the film looks back at them (D6), it is heard as they hear it: through the mask, with the wall's one tone in it"""
    a, dead = LEAD['P1'], DEAD; d2, d3, d4, d5 = on('D6.2'), on('D6.3'), on('D6.4'), on('D6.5'); rs, ot = Q('row_stops'), Q('one_turns'); f = {i: on(i) for i in ('P1', 'F1', 'F2', 'F3', 'P2', 'F4', 'F5', 'P3', 'P4', 'F6', 'F7', 'F9')}
    with D.above():
        W = lambda T0, T1, ks, what=None: D.lay('places', wind(T0, T1), T0, ks, 0, 'nave', -10, what)
        W(a, dead, [(a, -60), (a + .10, -27), (f['F1'], -26), (SHUT - .02, -25), (SHUT + .05, -39), (rs - .1, -38), (rs + .03, -72), (f['F6'] - .1, -72), (f['F6'] + .2, -33), (dead - .02, -28), (dead, -72)], 'P1, before it is seen: the wind of Kaledathela'); lo = V.pad([26, 33], SHUT - a, 'strings', a=.3, r=.02); D.lay('places', filt(lo, 60, None, 1), a, [(a, -60), (a + .3, -33), (SHUT - .05, -32), (SHUT, -72)], 0, 'nave', -8, 'the low fifth of the waste')
        put('notes', bell(2.), f['P1'], 0, .1, 'nave', -8, 'P1: her face where theirs was. Her bell', None, top=-19)
        for T0, T1 in ((d2, off('D6.2')), (d3, off('D6.3'))): put('creature', K.flat(T1 - T0), T0, 0, 0, None, 0, 'D6 again: all that, through the mask, and the wall\'s own tone, which has nothing in it' if T0 == d2 else None, 'widens' if T0 == d2 else None, False, top=-35)
        for k, q in enumerate(FIGURE): put('notes', V.harp(q, 2.2), f['F1'] - .07 + .30 * k, 0, -.2 + .1 * k, 'nave', 0, 'F1: her lamp, the five notes' if k == 0 else None, None, False, top=-22.5 + 20 * np.log10(1 - .06 * k))
        # the light, and whose it is
        b = found('F2', 8.0); x = V.pad([38, 50, 57, 63], SHUT - b, 'organ', a=.02, r=.004); x = x + st(mains(len(x), .3)) * .5; D.lay('notes', x, b, [(b, -60), (b + .25, -23.5), (f['F3'], -24.5), (f['P2'] - 4 * FR, -25), (f['P2'] - 3 * FR, -19), (d3, -19.5), (f['F4'], -23), (SHUT - .02, -24), (SHUT, -72)], .25, 'nave', -7, 'F2, before it is seen: the beam. The organ, and the mains hum'); put('notes', V.glass(86, 1.2), b + .06, 0, .4, 'nave', -2, 'and the glint of it', None, False, top=-28)
        T = found('F3', 12.75); put('notes', V.ding('hers'), T, 0, 0, 'nave', -1, 'F3: she has seen it. Her bell', None, top=-20.5); put('hits', V.bodhran(True), T, 0, 0, 'nave', -6, top=-23)
        T0, T1 = f['P2'] - 3 * FR, off('D6.3'); x = V.pad([45, 62, 69], T1 - T0, 'organ', a=.01, r=.03); put('notes', x, T0, 0, 0, 'nave', -7, 'P2, before it is seen: all of the organ. He is alone in the picture of M4', None, False, top=-21); s = Q('staff'); put('hits', K.staff(2), s, 0, .2, 'nave', -7, 'the foot of his staff', 'staff', top=-15); put('hits', K.lamps_on(4), s + FR, 0, 0, 'nave', -14, 'and all their lamps, with it', None, False, top=-18.5)
        # and they march. Behind everything from here on; then in front of it; then they stop
        j = int((rs - s - .3) / STEP)
        for i in range(j, -1, -1):
            T = rs - STEP * i; u = np.interp(T, [s, SHUT, f['P3'] + .2, rs - .6, rs], [0, .30, .62, .95, 1.]); x = K.tread(400 + 7 * i, 1 - .82 * u); x = x if u > .6 else filt(x, None, 900 + 3000 * u, 1); p = np.interp(T, [f['P3'], rs], [-.55, .10]) if T > f['P3'] - .3 else 0.
            put('hits', to(x, T, rs + .12, .0004, .03), T, 0, p, 'nave', -11 - 6 * u, 'they march: ten thousand, a long way off, in step' if i == j else 'and seven of them are near. They stop' if i == 0 else None, 'row_stops' if i == 0 else None, i == 0, top=-31 + 14.5 * u + (.5 if i == 0 else 0))
        # her iron. It shuts, and the organ and the wind stop with it
        for x_, g in ((15.0, -4.), (15.5, 0.)): put('hits', K.iron_down(int(x_ * 10)), found('F4', x_), 0, -.1, 'nave', -10, 'F4: iron on iron, down, and down' if x_ < 15.2 else None, None, False, top=-20 + g)
        put('hits', K.shut_iron(), SHUT, 0, 0, 'nave', -6, 'her hood is shut', None, top=-16)
        for k, T in enumerate(np.arange(SHUT + .75, rs - .2, 1.)): put('hits', V.kick(), T, 0, 0, 'nave', -12, 'F5: a heart, or a rotor' if k == 0 else None, None, False, top=-29 + k)
        # the hole; in it her two notes, tiny; and one of them turns round
        for j, (k, dt) in enumerate(((62, .19), (68, .37))): put('notes', V.glass(k + 12, 1.) + .5 * V.glass(k, 1.), rs + dt, 0, (-.12, .10)[j], 'nave', -9, 'in the hole her two notes, very small: she is still there' if j == 0 else None, None, False, top=-34)
        put('hits', K.cloth(.16, 471, 500, 2600, 2), ot, 0, .1, 'nave', -8, 'one of them turns its front to her', 'one_turns', False, top=-36); put('hits', K.relay(472), ot + .05, 0, .1, 'nave', -8, top=-39)
        # P4. They have stopped. And who is working the light: the hum of M1. She turns the great lamp by its handle: a heavy thing on a pivot. The hum of its arc goes down with the beam, a fifth, and where it stops it is the 60 Hz of everything that looks
        p4, f6, f7, h = f['P4'], f['F6'], f['F7'], Q('her_handle'); T, b = p4 - 2 * FR, f6 - .5 * FR; put('notes', to(loud(HUM_, -20, 'room', -14), T, b, .012, .02), T, 0, .15, None, 0, 'P4, before it is seen: the hum of M1, the same, to the sample. It is her at the light', None, False)
        u = np.arange(N(b - T)) / SR + T; w_ = K.signal.windows.hann(N(.05)); w_ /= w_.sum(); up = np.interp(u, [h + q for q, _ in TIP], [q for _, q in TIP]); up = K.signal.oaconvolve(np.pad(up, len(w_), 'edge'), w_, 'same')[len(w_):-len(w_)]; shiver = 1 - sum(q * np.exp(-((u - AIMED - d) / w) ** 2) for d, q, w in ((.022, .85, .011), (.075, .6, .012), (.135, .35, .014)))
        D.lay('notes', st(K.arc(1.5 ** ((up + 14) / 26), 37) * shiver), T, [(T, -50), (T + .07, -27), (h, -26), (AIMED - .02, -22), (AIMED + .16, -26), (b - .01, -26), (b + .02, -72)], -.2, 'nave', -17, 'the hum of a great arc lamp. It goes down with the beam')
        put('hits', K.hull_thump(44, .3), h + .52, 0, -.15, 'nave', -14, 'and rocks, once', None, False, top=-31)
        put('hits', K.slab(36, 118, .20, .25), h, 0, -.1, 'nave', -12, 'she puts her weight on it: a great iron thing lets go', 'her_handle', top=-23); put('hits', to(K.groan(1.1, 38, 205., 58.), h + .01, AIMED, .03, .008), h + .01, 0, -.1, 'nave', -12, 'and turns on its pivot, once', None, False, top=-20.5)
        x = K.slab(39, 82, .40, .12, 1.6); y = K.hull_thump(41, .5); x[:len(y)] += .8 * y[:len(x)]; put('hits', peak1(np.tanh(1.8 * peak1(x))), AIMED, 0, -.1, 'nave', -11, 'it stops dead. The arc shivers. It is pointing at somebody', None, top=-18.5)
        for j, dt in enumerate((.045, .115)): put('hits', K.clink(43 + j, 2350 - 300 * j, .14, .5), AIMED + dt, 0, -.25, 'nave', -14, 'its glass, in the ring' if j == 0 else None, None, False, top=-34 - 3 * j)
        # F6. It has found her
        x = V.pad([38, 45, 50, 57, 62, 63, 69], dead - b, 'organ', a=.02, r=.003, trem=.25)
        D.lay('notes', x, b, [(b, -30), (b + .02, -14.8), (b + .30, -15.6), (f7, -18), (f7 + .4, -19), (dead - .8, -17.5), (dead - .02, -16), (dead, -72)], 0, 'nave', -12, 'F6, on the cut: the light lands on her. All of it'); D.lay('notes', st(mains(N(dead - b), .02)), b, [(b, -40), (b + .02, -25), (f7, -24), (dead - .02, -23), (dead, -72)], 0, None, 0, 'the mains hum of it goes on')
        # F7. Everything rises. She looks at it
        n = N(dead - f7); r = np.linspace(0, 1, n); x = falling(5.4 - np.cumsum(.30 + 1.1 * r ** 2) / SR, 300., 1.2, seed=3, bright=1.6); D.lay('notes', x, f7, [(f7, -34), (f7 + .8, -27), (dead - .5, -20), (dead - .02, -16), (dead, -72)], 0, 'nave', -14, 'F7: everything rises. It is the tunnel\'s falling, turned over')
        put('notes', to(V.ding('hers'), found('F7', 20.0), dead), found('F7', 20.0), 0, 0, 'nave', -5, 'she turns to it. Her bell', None, top=-18); put('notes', V.whistle(80, .7, 81), found('F7', 21.25), 0, 0, 'nave', -2, 'her eyes narrow', None, False, top=-25)
        x = V.timp(26, 1.6) * .9; k_ = V.kick() * .9; x[:len(k_)] += k_; g_ = V.glass(56, .5) * .3; x[:len(g_)] += g_; m = N(.03); x[:m] += .5 * filt(white(m, 9), 300, 5000) * np.linspace(1, 0, m); put('hits', to(x, dead, dead + .22, .0008, .10), dead, 0, 0, None, 0, 'and it goes out. After that there is nothing at all', None, top=-13)
        # F9. Nothing, for as long as it takes; and then, very small, her iron
        W(found('F9', 26.5) - .15, d5 + 2., [(found('F9', 26.5) - .15, -72), (found('F9', 26.75) + .3, -38), (found('F9', 26.75) + 1.2, -34), (d5, -35), (d5 + 1.9, -60)])
        o1, o2 = found('F9', 26.5), found('F9', 26.75); V.rng = np.random.default_rng(265); put('hits', V.bp(V.nz(N(.2)), 1500, 5200) * np.hanning(N(.2)), o2 - .17, 0, 0, 'nave', -8, 'F9: her iron, up', None, False, top=-32); put('notes', V.harp(62, 3.) + .7 * V.harp(50, 3.), o2, 0, 0, 'nave', 0, 'her lamp comes back, and her bell with it', None, top=-19); put('notes', bell(3.), o2 + .02, 0, 0, 'nave', -2, None, None, False, top=-24.5)
        for k, (note, p) in enumerate(zip((69, 74, 77, 76, 81), (-.5, .6, -.7, .7, -.4))): put('notes', V.harp(note, 3.) + .17 * V.glass(note + 12, 3.), found('F9', 28. + .5 * k), 0, p, 'nave', 1.5, 'and is answered: one lamp, and another, along the horizon' if k == 0 else None, None, k == 0, top=-22)
        c0 = f['F9'] + .5; D.lay('notes', V.pad([38, 50, 57, 62, 66], d5 + 2. - c0, 'choir', a=1.2, r=.5), c0, [(c0, -60), (c0 + 1.6, -27), (d5, -24.5), (d5 + 1.9, -48)], 0, 'nave', -4, 'a choir you could take for the wind. The F sharp is back'); put('notes', V.harp(62, 2.6) + .7 * V.harp(66, 2.6), d5 - .02, 0, 0, 'nave', 0, 'the last of it is heard through the mask: D6 has come back', 'eyes_close', False, top=-24)
        # the lamp in their hand
        T = Q('looks_down'); x = roomed(HUM_, 'room', -14); D.lay('notes', x, T, [(T, -26), (T + .4, -24), (T + 1.6, -25.5), (T + 3.0, -36), (T + 3.9, -60)], 0, None, 0, 'they look down at their lamp: the hum of M1. This time nothing cuts it off, and it goes up to D', 'looks_down')
def heard():
    """after the rooms, before the layers are joined: what goes through the mask"""
    D.muffle(Q('mask_on') + .02, off('M1.1'), g=1.35); D.muffle(LEAD['M3'], off('M3'), g=1.25); every = ('notes', 'places', 'hits')
    D.muffle(on('D6.2'), off('D6.2'), stems=every); D.muffle(on('D6.3'), off('D6.3'), how=lambda x: 2.4 * K.in_glass(x), stems=('notes',)); D.muffle(on('D6.3'), off('D6.3'), stems=('places', 'hits')); D.muffle(on('D6.5'), Q('looks_down') - .02, stems=every, g=1.2)
def cuts(): return [off('M1.1'), off('M2.1'), off('M3'), LEAD['M5'], off('M5'), off('M2.2'), off('M6'), off('V2.2'), off('M1.2'), SHUT + .30, Q('row_stops') + .13, DEAD + .01, off('V4')]
