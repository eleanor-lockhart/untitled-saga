from kit import *
W, H = 1920, 1080; cam = Cam((0, 0, 0), (0, 1, 0), 35); im = np.zeros((H, W, 3), np.float32) + LIN[2]
for k, (x, z, d, f) in enumerate([(-55, 45, 280, (1, 0, 0)), (60, 45, 280, (.7, .7, .2)), (-60, 0, 280, (.5, .8, .3)), (50, 0, 280, (-.8, .5, -.1)), (-60, -40, 700, (1, .3, .1)), (60, -60, 700, (.5, .8, .3)), (200, -100, 1200, (1, .5, .1))]):
    s = Ship((x, d, z), f, 1.); print(s.draw(im, cam, key=(-.3, .2, 1))); lamp(im, *project(cam, s.lamp, W, H))
save('out/designs/wip/ship.png', finish(im, 1))
