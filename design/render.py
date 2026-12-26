#!/usr/bin/env python3
"""Draws the emblem of Empress, its icon and the two wordmarks, all from one set of contours.
The way of drawing is that of design/render.py in the Canary repository. The outline of the body is that of design/relief in the Emperor
repository, without the two cuts in the back, so that the two emperor penguins stand together.

Install cairocffi numpy pillow fonttools. For crowned artwork use sh publish.sh LibreBodoni-Regular.ttf. Running this helper alone writes uncrowned intermediates."""
import hashlib, re, sys
import cairocffi as cairo, numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont
from PIL import Image

# Pixels while drawing, samples across one of them, and how many of them make one pixel of the picture.
N, S, Q = 1024, 2, 2
# Each paint gives the cool and warm corners of one enamel field.
INK = {
    'line': ((0x14, 0x37, 0x54), (0x08, 0x15, 0x28)), 'ice': ((0xd6, 0xf4, 0xf5), (0x93, 0xca, 0xcc)),
    'white': ((0xff, 0xfe, 0xfa), (0xf5, 0xf9, 0xf5)), 'pupil': ((0x06, 0x17, 0x26), (0x03, 0x0a, 0x20)),
    'dusk': ((0x4d, 0x5a, 0x96), (0x16, 0x1f, 0x4a)), 'blush': ((0xff, 0xf0, 0xc4), (0xff, 0xc4, 0x6b)),
    'lilac': ((0xff, 0xd4, 0xfb), (0xd7, 0x7f, 0xd0)), 'ruby': ((0xff, 0x9b, 0xe6), (0xc2, 0x37, 0x8f)),
}
# Contours in a square of 1000 units: M, L and C as in SVG. Later plates cover earlier ones.
BODY = 'M 98 770 C 122 664 196 566 238 462 C 262 402 266 338 288 270 C 326 150 414 80 520 80 C 606 80 660 122 692 176 C 780 150 874 142 920 148 C 852 188 766 248 726 298 C 676 366 700 440 750 522 C 802 606 832 692 830 772 C 756 862 648 930 530 958 C 372 942 212 884 98 770 Z'
# The edge is a stroke around the body, half of which it covers. Everything else is cut off at its outline.
EDGE = [('ice', 21)]
PLATES = [
    ('line', BODY),
    # The light on her crown, down the slender neck and over the shoulder
    ('dusk', 'M 312 286 C 346 178 420 108 516 108 C 566 108 612 126 646 162 C 540 124 408 148 354 300 C 334 372 332 428 298 492 C 262 558 216 618 178 690 L 132 700 C 172 596 246 516 274 440 C 292 390 296 340 312 286 Z'),
    # Belly, and its shadow
    ('ice', 'M 318 872 C 350 726 474 656 562 556 C 612 498 636 444 648 384 C 662 490 726 562 760 640 C 784 692 796 728 796 766 C 728 838 626 898 526 924 C 454 916 380 896 318 872 Z'),
    ('white', 'M 318 872 C 350 726 474 656 562 556 C 612 498 636 444 648 384 C 660 488 720 556 750 624 C 710 740 614 846 508 920 C 428 910 374 892 318 872 Z'),
    # The patch beside the head: long and fine, like a drop
    ('blush', 'M 268 768 C 366 612 344 402 454 330 C 534 282 594 340 550 436 C 514 520 386 616 268 768 Z'),
    ('ruby', 'M 268 768 C 372 578 464 536 536 420 C 508 528 388 624 268 768 Z'),
    ('white', 'M 396 462 C 404 392 430 354 474 346 C 436 372 432 404 422 438 C 412 470 402 486 390 500 Z'),
    # The stripe on the bill, lilac as it is in some of her kind
    ('lilac', 'M 640 296 C 702 246 806 196 874 170 C 776 224 710 284 674 346 Z'),
    ('ruby', 'M 674 346 L 660 326 C 700 282 746 248 808 210 C 754 250 710 288 674 346 Z'),
    # The ring around the eye, drawn out a little to the back
    ('ice', 'M 480 192 C 500 196 512 190 524 178 C 548 158 590 164 602 194 C 612 224 592 252 562 252 C 534 252 520 234 512 216 C 504 208 492 202 480 192 Z'),
]
DOTS = [('pupil', 562, 208, 30), ('white', 571, 198, 11)]


def trace(c, path):
    t = re.findall(r'[MLCZ]|-?\d+', path); i = 0
    while i < len(t):
        k = t[i]; i += 1
        n = {'M': 2, 'L': 2, 'C': 6, 'Z': 0}[k]
        while True:
            p = [int(v) for v in t[i:i + n]]; i += n
            {'M': c.move_to, 'L': c.line_to, 'C': c.curve_to, 'Z': c.close_path}[k](*p)
            if i >= len(t) or t[i].isalpha(): break


def plates():
    """The number of the plate seen by every sample. Not antialiased: samples are averaged later."""
    s = cairo.ImageSurface(cairo.FORMAT_A8, N * S, N * S); c = cairo.Context(s); c.set_antialias(cairo.ANTIALIAS_NONE)
    c.scale(N * S / 1000); c.set_operator(cairo.OPERATOR_SOURCE); c.set_line_join(cairo.LINE_JOIN_ROUND); names = [None]
    def ink(k): names.append(k); c.set_source_rgba(0, 0, 0, (len(names) - 1) / 255)
    for k, w in EDGE: ink(k); trace(c, BODY); c.fill_preserve(); c.set_line_width(2 * w); c.stroke()
    c.save(); trace(c, BODY); c.clip()
    for k, p in PLATES: ink(k); trace(c, p); c.fill()
    c.restore()
    for k, x, y, r in DOTS: ink(k); c.arc(x, y, r, 0, 7); c.fill()
    s.flush(); return np.frombuffer(s.get_data(), np.uint8).reshape(N * S, s.get_stride())[:, :N * S].copy(), names


def emblem():
    ids, names = plates()
    one = np.array([names.index('line') if k == 'line' else i for i, k in enumerate(names)], np.uint8)
    mid = one[ids[S // 2::S, S // 2::S]]
    # Distance to the edge of each plate, in thirds of a pixel, up to 16 pixels of the picture.
    same = np.ones((N, N), bool)
    for a, d in ((0, 1), (0, -1), (1, 1), (1, -1)): same &= np.roll(mid, d, a) == mid
    dist = np.where(same & (mid > 0), 10 ** 6, 0)
    for _ in range(26 * Q):
        for dy, dx, w in ((0, 1, 3), (0, -1, 3), (1, 0, 3), (-1, 0, 3), (1, 1, 4), (1, -1, 4), (-1, 1, 4), (-1, -1, 4)):
            dist = np.minimum(dist, np.roll(dist, (dy, dx), (0, 1)) + w)
    d = np.minimum(dist / Q, 48.); h = np.where(mid > 0, d * (96 - d) / 2304 * 3.4 * Q, 0)
    # Light from above left, compared with a flat plate, then smoothed inside each plate.
    gy, gx = np.gradient(h); light = (.72 + gx * .42 + gy * .55) / np.sqrt(gx * gx + gy * gy + 1) / .72
    k = np.array([1, 6, 15, 20, 15, 6, 1]); k = np.convolve(np.convolve(k, k), [1, 2, 1]); r = len(k) // 2
    num = np.zeros((N, N)); den = np.zeros((N, N))
    for v in range(-r, r + 1):
        for u in range(-r, r + 1):
            m = (np.roll(mid, (v, u), (0, 1)) == mid) * (k[v + r] * k[u + r]); num += m * np.roll(light, (v, u), (0, 1)); den += m
    light = num / den
    y, x = np.mgrid[0:N, 0:N]; ramp = np.minimum((2 * y + x) / 6 / 256 / Q, 1)[..., None]
    colour = np.zeros((len(names), N, N, 3))
    for i, name in enumerate(names):
        if name:
            a, b = (np.array(c, float) for c in INK[name]); base = a * (1 - ramp) + b * ramp
            q = 1 + (light - 1)[..., None] * (.30 if name in ('line', 'pupil') else .58)
            colour[i] = np.clip(base * q + np.maximum(q - 1.012, 0) * (255 - base) * .62, 0, 255)
    out = np.zeros((N, N, 4)); block = ids.reshape(N, S, N, S).transpose(0, 2, 1, 3).reshape(N, N, S * S)
    for j in range(S * S):
        i = block[..., j]; on = i > 0
        out[..., :3] += np.where(on[..., None], colour[i, y, x], 0); out[..., 3] += on
    out = out.reshape(N // Q, Q, N // Q, Q, 4).sum((1, 3)); n = np.maximum(out[..., 3:], 1)
    return np.concatenate([out[..., :3] / n, out[..., 3:] / (S * Q) ** 2 * 255], 2).round().astype(np.uint8)


def wordmark(logo, font, dark, name='Empress'):
    W, H, em, side, gap, s4 = 1440, 360, 211, 304, 48, 4
    f = TTFont(font); g = f.getGlyphSet(); cmap = f.getBestCmap(); u = f['head'].unitsPerEm
    glyphs = [g[cmap[ord(c)]] for c in name]; width = sum(q.width - 6 * u / 1000 for q in glyphs) * em / u
    y, x = np.mgrid[0:H, 0:W]; r = ((3 * x + 2 * y) / (3 * W + 2 * H))[..., None]
    (a, b), ink = (((0x14, 0x2f, 0x45), (0x08, 0x17, 0x26)), (0xf8, 0xf6, 0xef)) if dark else (((0xf2, 0xf5, 0xf4), (0xff, 0xfc, 0xf5)), (0x10, 0x24, 0x37))
    im = np.array(a) * (1 - r) + np.array(b) * r
    s = cairo.ImageSurface(cairo.FORMAT_A8, W * s4, H * s4); c = cairo.Context(s); c.scale(s4); left = (W - side - gap - width) / 2; at = left + side + gap
    for q in glyphs:
        pen = DecomposingRecordingPen(g); q.draw(pen); c.save(); c.translate(at, 239); c.scale(em / u, -em / u); now = (0, 0)
        for op, p in pen.value:
            if op == 'moveTo': c.move_to(*p[0]); now = p[0]
            elif op == 'lineTo': c.line_to(*p[0]); now = p[0]
            elif op == 'curveTo': c.curve_to(*p[0], *p[1], *p[2]); now = p[2]
            elif op == 'qCurveTo':
                p = list(p)
                for i in range(len(p) - 1):
                    e = p[-1] if i == len(p) - 2 else ((p[i][0] + p[i + 1][0]) / 2, (p[i][1] + p[i + 1][1]) / 2); m = p[i]
                    c.curve_to(now[0] + 2 / 3 * (m[0] - now[0]), now[1] + 2 / 3 * (m[1] - now[1]), e[0] + 2 / 3 * (m[0] - e[0]), e[1] + 2 / 3 * (m[1] - e[1]), *e); now = e
            else: c.close_path()
        c.restore(); c.fill(); at += (q.width - 6 * u / 1000) * em / u
    s.flush(); m = np.frombuffer(s.get_data(), np.uint8).reshape(H * s4, -1)[:, :W * s4].reshape(H, s4, W, s4).mean((1, 3))[..., None] / 255
    im = im * (1 - m) + np.array(ink) * m
    p = np.array(Image.fromarray(logo, 'RGBA').convert('RGBa').resize((side, side), Image.LANCZOS)).astype(float); l = round(left)
    part = im[28:28 + side, l:l + side]; part[:] = part * (1 - p[..., 3:] / 255) + p[..., :3]
    return Image.fromarray(im.clip(0, 255).round().astype(np.uint8), 'RGB')


if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    logo = emblem(); Image.fromarray(logo, 'RGBA').save('mascot.png')
    Image.fromarray(logo, 'RGBA').convert('RGBa').resize((64, 64), Image.LANCZOS).convert('RGBA').save('icon.png')
    for dark in (False, True): wordmark(logo, sys.argv[1], dark).save('dark.png' if dark else 'light.png')
    with open('SHA256SUMS', 'w', newline='\n') as f:
        for n in ('mascot.png', 'icon.png', 'light.png', 'dark.png'): f.write(f'{hashlib.sha256(open(n, "rb").read()).hexdigest()}  {n}\n')
