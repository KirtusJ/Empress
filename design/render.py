#!/usr/bin/env python3
"""Draws the emblem of Empress, its icon and the two wordmarks, all from one set of contours.
The way of drawing is that of design/render.py in the Canary repository. The outline of the body is that of design/relief in the Emperor
repository, without the two cuts in the back, so that the two emperor penguins stand together.

usage: pip install cairocffi numpy pillow fonttools, then render.py LibreBodoni-Regular.ttf"""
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
BODY = 'M 84 732 C 112 628 142 520 182 420 C 249 220 346 58 502 58 C 591 58 646 105 690 161 C 785 134 894 119 938 124 C 871 169 769 236 727 286 C 666 358 698 432 755 519 C 810 599 843 692 841 774 C 765 861 650 935 526 963 C 356 944 193 865 84 732 Z'
# The edge is a stroke around the body, half of which it covers. Everything else is cut off at its outline.
EDGE = [('ice', 21)]
PLATES = [
    ('line', BODY),
    # The light on her crown and back
    ('dusk', 'M 207 389 C 270 186 375 85 495 85 C 544 85 601 105 643 151 C 535 104 365 119 282 376 C 262 452 232 536 190 610 L 152 560 Z'),
    # Belly, and its shadow
    ('ice', 'M 299 866 C 330 714 459 643 553 544 C 606 489 628 435 643 371 C 659 484 728 555 765 635 C 790 686 804 724 805 763 C 734 838 625 899 518 927 C 442 917 360 892 299 866 Z'),
    ('white', 'M 299 866 C 330 714 459 643 553 544 C 606 489 628 435 643 371 C 657 481 721 545 753 614 C 713 737 611 850 501 923 C 413 911 355 889 299 866 Z'),
    # The patch beside the head
    ('blush', 'M 256 740 C 342 566 310 335 438 285 C 528 248 590 311 546 413 C 509 497 378 570 256 740 Z'),
    ('ruby', 'M 256 740 C 352 531 446 506 520 399 C 463 530 334 609 256 740 Z'),
    ('white', 'M 365 435 C 378 347 412 302 460 299 C 411 325 410 366 397 403 C 383 441 370 455 355 473 Z'),
    # The stripe on the bill, lilac as it is in some of her kind
    ('lilac', 'M 632 281 C 699 230 809 179 886 149 C 778 208 708 273 669 340 Z'),
    ('ruby', 'M 669 340 L 654 316 C 695 270 743 236 815 192 C 756 237 708 278 669 340 Z'),
]
DOTS = [('ice', 555, 197, 39), ('pupil', 557, 197, 27), ('white', 565, 188, 10)]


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
