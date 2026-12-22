"""funktion: a container ship on a simulated ocean, ray traced into pure ASCII.

    pip install numpy pillow
    python abyss.py            # abyss.gif (seamless loop) and abyss.png
    python abyss.py --still    # just the png

There is no picture underneath: every mark is a printable character on one flat
background colour. Per frame:

  1. OCEAN   A JONSWAP wave spectrum is evolved in Fourier space and brought back
             with inverse FFTs (Tessendorf). Two cascades of different size hide
             tiling. Each wave obeys w^2 = g k, with w rounded to a whole number
             of cycles per loop, so the sea repeats exactly.
  2. SHIP    Convex solids (sets of half-spaces) hit by analytic ray tests. It
             floats: heave, pitch and roll are a least-squares plane through the
             water under the hull.
  3. LIGHT   Fresnel reflection, traced reflections of ship and sky, and
             Cox-Munk style sun and moon glitter from the statistics of wave slopes.
  4. GLYPHS  Each cell is a 4x8 patch of light. Every printable character is
             measured the same way, and the closest shape wins.
"""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ framing
COLS, ROWS, CW, CH = 200, 78, 8, 15          # 1600 x 1170
SX, SY = 4, 8                                # light samples per character
PW, PH = COLS * SX, ROWS * SY
HORIZON = 33.0                               # row
FOCAL = 990.0                                # pixels
EYE = 9.0                                    # camera height
FRAMES, MS = 48, 100
LOOP = FRAMES * MS / 1000
PAGE = (13, 17, 23)                          # GitHub dark
G, TAU = 9.81, math.tau
MENLO = "/System/Library/Fonts/Menlo.ttc"    # macOS; elsewhere point this at a bold monospace font

# view rays through every sample
_x = ((np.arange(PW) + .5) * CW / SX - COLS * CW / 2) / FOCAL
_y = (HORIZON * CH - (np.arange(PH) + .5) * CH / SY) / FOCAL
U, V = (a.astype(np.float32) for a in np.meshgrid(_x, _y))


def norm(a):
    return a / np.sqrt((a * a).sum(-1, keepdims=True))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# -------------------------------------------------------------------- ocean
class Cascade:
    """One square tile of sea, N x N, evolved in Fourier space."""

    def __init__(self, size, rms, peak, chop, seed, n=256):
        self.size, self.n, self.chop = size, n, chop
        k1 = np.fft.fftfreq(n, size / n) * TAU
        self.kx, self.kz = np.meshgrid(k1, k1)
        k = np.hypot(self.kx, self.kz)
        k[0, 0] = 1
        self.k = k
        omega = np.sqrt(G * k)
        w0 = TAU / LOOP
        self.w = np.maximum(np.round(omega / w0), 1) * w0        # whole cycles per loop
        # JONSWAP energy, spread around the wind direction
        wp = math.sqrt(G * TAU / peak)
        sigma = np.where(omega <= wp, .07, .09)
        r = np.exp(-(omega - wp) ** 2 / (2 * sigma ** 2 * wp ** 2))
        s = omega ** -5. * np.exp(-1.25 * (wp / omega) ** 4) * 3.3 ** r
        wind = np.array([-.55, -.83])
        cos = (self.kx * wind[0] + self.kz * wind[1]) / k
        s = s * (.12 + np.clip(cos, 0, 1) ** 2) / k ** 1.5        # to wavenumber space
        s[0, 0] = 0
        s[k > .8 * k1.max()] = 0
        rng = np.random.default_rng(seed)
        self.h0 = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * np.sqrt(s / 2)
        self.h0c = np.conj(np.roll(self.h0[::-1, ::-1], (1, 1), (0, 1)))
        self.h0, self.h0c = (a * rms / self._field(0)[0].std() for a in (self.h0, self.h0c))

    def _field(self, t):
        e = np.exp(1j * self.w * t)
        spec = self.h0 * e + self.h0c * np.conj(e)
        inv = lambda s: np.fft.ifft2(s).real
        dx, dz = 1j * self.kx / self.k, 1j * self.kz / self.k
        return inv(spec), inv(dx * spec), inv(dz * spec), inv(1j * self.kx * spec), \
            inv(1j * self.kz * spec), spec

    def update(self, t):
        h, dx, dz, sx, sz, spec = self._field(t)
        inv = lambda s: np.fft.ifft2(s).real
        c = self.chop
        # Jacobian of the horizontal motion: where it folds, the crest breaks
        jxx = 1 - c * inv(self.kx ** 2 / self.k * spec)
        jzz = 1 - c * inv(self.kz ** 2 / self.k * spec)
        jxz = c * inv(self.kx * self.kz / self.k * spec)
        jac = jxx * jzz - jxz ** 2
        # particles move sideways toward crests; undo that to get height over a fixed point
        n, cell = self.n, self.size / self.n
        gz, gx = np.mgrid[0:n, 0:n].astype(float)
        qx, qz = gx, gz
        for _ in range(3):
            qx, qz = gx - c * bilinear(dx, qx, qz) / cell, gz - c * bilinear(dz, qx, qz) / cell
        maps = [bilinear(m, qx, qz) for m in (h, sx, sz, jac)]
        # blurred copies for distant water, and the slope energy each one lost
        self.levels = []
        full = maps[1].var() + maps[2].var()
        for i in range(7):
            blur = cell * 2 ** i * .6
            f = np.exp(-(self.k * blur) ** 2 / 2) if i else 1
            lev = [np.fft.ifft2(np.fft.fft2(m) * f).real.astype(np.float32) for m in maps]
            self.levels.append((lev, full - lev[1].var() - lev[2].var()))
        self.height = self.levels[0][0][0]

    def heights(self, x, z):
        s = self.n / self.size
        return bilinear(self.height, x * s, z * s)

    def shade(self, x, z, footprint):
        """Slopes, folding and lost slope variance at a given blur."""
        s = self.n / self.size
        lod = np.clip(np.log2(np.maximum(footprint * s / .6, 1)), 0, 5.999)
        out = np.zeros((4, x.size), np.float32)
        for i in range(7):
            w = np.clip(1 - np.abs(lod - i), 0, 1)
            m = w > 0
            if m.any():
                lev, lost = self.levels[i]
                for j in range(3):
                    out[j, m] += w[m] * bilinear(lev[j + 1], x[m] * s, z[m] * s)
                out[3, m] += w[m] * max(lost, 0)
        return out


def bilinear(a, x, z):
    n = a.shape[0]
    xi, zi = np.floor(x).astype(np.int32), np.floor(z).astype(np.int32)
    fx, fz = x - xi, z - zi
    x0, z0, x1, z1 = xi % n, zi % n, (xi + 1) % n, (zi + 1) % n
    return ((a[z0, x0] * (1 - fx) + a[z0, x1] * fx) * (1 - fz)
            + (a[z1, x0] * (1 - fx) + a[z1, x1] * fx) * fz)


# --------------------------------------------------------------------- ship
SHIP_POS, YAW = np.array([15., 0, 80.]), math.radians(146)     # bow toward us, left
DECK = 8.0
BAYS = [3, 3, 4, 3, 4, 3, 2]                              # container tiers
# container paint: the cool end of the sky, so it stands off the sunset, with warm accents
BOXC = np.array([(.46, .30, 1.), (.20, .42, 1.), (1., .56, .16), (.30, .62, 1.),
                 (.84, .26, .78), (.34, .30, .92), (1., .36, .34)])


def box(x0, x1, y0, y1, z0, z1):
    return [(1, 0, 0, x1), (-1, 0, 0, -x0), (0, 1, 0, y1), (0, -1, 0, -y0), (0, 0, 1, z1), (0, 0, -1, -z0)]


def solid(planes):
    p = np.array(planes, float)
    size = np.linalg.norm(p[:, :3], axis=1, keepdims=True)
    return (p / size).astype(np.float32)


HULL, BOXES, HOUSE, WHITE, STACK, STEEL = range(6)
bow = [(7, -2.2, 21, 7 * 32 + 21 * 7 - 2.2 * 8), (7, -2.2, -21, 7 * 32 + 21 * 7 - 2.2 * 8), (1, -.75, 0, 44.5)]
PARTS = [(solid(box(-46, 60, -4, DECK, -7, 7) + bow + [(-1, -.3, 0, 45)]), HULL),
         (solid(box(33, 60, DECK - .5, DECK + 3, -7, 7) + bow), HULL)]
for i, tiers in enumerate(BAYS):
    PARTS.append((solid(box(-25.5 + i * 8.1, -25.5 + i * 8.1 + 7.5, DECK, DECK + tiers * 4, -6.8, 6.8)), BOXES))
PARTS += [(solid(box(-36, -28, DECK, 31, -6, 6)), HOUSE),
          (solid(box(-36.5, -27, 30.5, 34.5, -8.6, 8.6)), HOUSE),
          (solid(box(-33, -30.5, 34.5, 36, -3, 3)), WHITE),
          (solid(box(-32.2, -31.4, 36, 42, -.4, .4)), STEEL),
          (solid(box(-32.1, -31.5, 39, 39.6, -3, 3)), STEEL),
          (solid(box(-43, -38, DECK, 27, -3, 3)), STACK),
          (solid(box(-45.5, -37, DECK, 11, -6, 6)), WHITE),
          (solid(box(40.6, 41.4, DECK, 22, -.4, .4)), STEEL),
          (solid(box(40.7, 41.3, 18, 18.6, -2.4, 2.4)), STEEL)]


def rotation(pitch, roll):
    cy, sy = math.cos(YAW), math.sin(YAW)
    yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    return yaw @ np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def trace_ship(o, d, rot, pos):
    """Nearest hit of each ray. Returns t, part index and local normal/position."""
    lo, ld = ((o - pos) @ rot).astype(np.float32), (d @ rot).astype(np.float32)
    lo = np.broadcast_to(lo, ld.shape)
    best = np.full(len(ld), np.inf, np.float32)
    part = np.full(len(ld), -1)
    normal = np.zeros_like(ld)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, (planes, _) in enumerate(PARTS):
            denom = ld @ planes[:, :3].T
            t = (planes[:, 3] - lo @ planes[:, :3].T) / denom
            enter = np.where(denom < 0, t, -np.inf)
            face = enter.argmax(1)
            near = enter[np.arange(len(t)), face]
            far = np.where(denom > 0, t, np.inf).min(1)
            hit = (near < far) & (near > 0) & (near < best)
            best[hit], part[hit], normal[hit] = near[hit], i, planes[face[hit], :3]
    return best, part, normal, lo + ld * np.where(np.isfinite(best), best, 0)[:, None]


MOON = norm(np.array([.635, .345, 1.]))
SUN = norm(np.array([-.585, .034, 1.]))
WARM = norm(np.array([-1., .30, -.12]))                         # sunlight wrapping round the bow
KEY = norm(np.array([-.35, .55, -1.]))                          # soft fill from behind us


def shade_ship(part, n, q, rot):
    wn = n @ rot.T
    kind = np.array([k for _, k in PARTS])[part]
    light = .30 + .22 * wn[:, 1] + .85 * np.clip(wn @ KEY, 0, 1) + .25 * np.clip(wn @ MOON, 0, 1)
    sun = np.clip(wn @ WARM, 0, 1)[:, None] * np.array((1.0, .46, .20))
    albedo, glow = np.zeros((len(part), 3)), np.zeros((len(part), 3))
    x, y, z = q.T
    along = np.where(np.abs(n[:, 0]) > .7, z, x)                # coordinate running across the face
    side = np.abs(n[:, 1]) < .5

    m = kind == HULL
    paint = np.where((y < 1.6)[:, None], (1.2, .18, .36), (.40, .32, 1.12))
    albedo[m] = paint[m]
    stripe = m & side & (np.abs(y - 6.6) < .42)
    albedo[stripe] = (1., .50, .30)
    seam = m & side & ((np.abs(along % 7.5 - .2) < .2) | (np.abs(y - 3.9) < .16)) & (y > 1.6)
    albedo[seam] *= .35
    port = m & side & (np.abs(y - 5.2) < .42) & (np.abs(x % 6 - 3) < .42) & (x < 30)
    glow[port] = (1.15, .58, .16)

    m = kind == BOXES
    tier = np.floor((y - DECK) / 4 + 1e-3)
    column = np.floor((along + 6.8) / 3.4 + 1e-3) * (np.abs(n[:, 0]) > .7)
    code = (part * 7 + tier * 5 + column * 3 + (part * tier) % 4).astype(int)
    albedo[m] = BOXC[code % len(BOXC)][m]
    ty = (y - DECK) % 4
    ribs = np.where(np.abs(n[:, 0]) > .7, 0, .16 * np.sign(np.sin(x * TAU / 1.42)))
    albedo[m] *= (1 - np.abs(ribs[m]) + ribs[m])[:, None]
    gap = m & side & ((ty < .34) | ((np.abs(n[:, 0]) > .7) & ((along + 6.8) % 3.4 < .3)))
    albedo[gap] *= .12

    m = (kind == HOUSE) | (kind == WHITE)
    albedo[m] = (.78, .50, .98)
    deck_line = m & side & ((y - DECK) % 3.5 < .35)
    albedo[deck_line] *= .3
    h = kind == HOUSE
    top = h & side & (y > 31.6) & (y < 33.7)
    glow[top & (along % 2.0 > .45)] = (1.25, .66, .16)
    albedo[top] = .05
    cabin = h & side & (y < 30) & ((y - DECK) % 3.5 > 1.2) & ((y - DECK) % 3.5 < 2.6) & (along % 2.6 > 1.2)
    lit = np.sin(np.floor(along / 2.6) * 12.9 + np.floor((y - DECK) / 3.5) * 78.2) > -.35
    glow[cabin & lit] = (1.15, .54, .13)
    albedo[cabin] = .06

    m = kind == STACK
    albedo[m] = (.30, .22, .58)
    albedo[m & (y > 20) & (y < 24.5)] = (.95, .24, .42)
    albedo[m & (np.abs(y - 22.2) < .5)] = (1., .62, .25)
    albedo[kind == STEEL] = (.62, .46, .82)
    return albedo * light[:, None] * 1.05 + (albedo * .8 + .12) * sun + glow


# ---------------------------------------------------------------------- sky
STOPS = np.array([-.02, .0, .035, .085, .15, .24, .36, .55])
TONES = np.array([(1.0, .70, .26), (1.0, .66, .24), (1.0, .42, .26), (.82, .22, .42), (.46, .16, .52),
                  (.20, .15, .50), (.09, .11, .36), (.045, .06, .22)])
LATTICE = np.random.default_rng(5).random((64, 64)).astype(np.float32)


def fbm(x, y, octaves=5):
    total, amp = 0, .5
    for i in range(octaves):
        total = total + amp * bilinear(LATTICE, x * 2 ** i + i * 17.3, y * 2 ** i + i * 9.1)
        amp *= .5
    return total


def soft(a, r):
    fy, fx = np.fft.fftfreq(PH)[:, None], np.fft.fftfreq(PW)[None, :] * SY / SX * CW / CH
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (math.pi * r) ** 2 * (fx ** 2 + fy ** 2))).real


def sky(d, p, detail=True):
    flat = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2) + 1e-6
    e = d[:, 1] / flat
    col = np.stack([np.interp(e, STOPS, TONES[:, i]) for i in range(3)], 1)
    az = d[:, 0] / flat
    ember = np.exp(-((az - .03) / .42) ** 2) * np.exp(-np.clip(e, 0, 9) / .075)
    col = col * (.62 + .25 * ember[:, None]) + ember[:, None] * np.array((.42, .20, .03))
    if detail:                                                   # domain-warped cloud decks
        u, v = az * 3.2, e * 15
        cx, cy = .16 * math.cos(p * TAU), .16 * math.sin(p * TAU)
        wx, wy = fbm(u * 1.3 + cx, v * .8 + cy, 3), fbm(u * 1.3 + 5 - cy, v * .8 + cx, 3)
        c = fbm(u * 1.6 + 1.9 * wx + cx, v * 1.1 + 1.6 * wy, 5)
        cover = smoothstep(.47, .66, c) * smoothstep(.0, .05, e) * (1 - smoothstep(.27, .42, e))
        below = fbm(u * 1.6 + 1.9 * wx + cx, (v - .55) * 1.1 + 1.6 * wy, 4)
        lining = np.clip((c - below) * 5 + .35, 0, 1)[:, None]    # lit from beneath
        warm = np.stack([np.interp(e, [0, .15, .4], t) for t in ((1.1, 1., .5), (.5, .36, .3), (.25, .5, .8))], 1)
        col = col * (1 - .72 * cover[:, None]) + cover[:, None] * (lining * warm * .95 + .05)
    su = d[:, 0] / np.maximum(d[:, 2], 1e-3) - SUN[0] / SUN[2]
    sv = d[:, 1] / np.maximum(d[:, 2], 1e-3) - SUN[1] / SUN[2]
    rho = np.sqrt(su * su + sv * sv) / .105
    halo = np.exp(-np.clip(rho - 1, 0, 9) * 1.5) * (d[:, 2] > 0)
    col += halo[:, None] * np.array((.42, .15, .04))
    disc = smoothstep(1.02, .97, rho) * (d[:, 2] > 0)
    limb = np.sqrt(np.clip(1 - rho * rho, 0, 1))
    height = np.clip(sv / .105 * .5 + .5, 0, 1)[:, None]
    fire = np.array((1.9, .42, .30)) * (1 - height) + np.array((2.2, 1.35, .30)) * height
    bars = 1 - .8 * smoothstep(.15, .5, np.sin(sv * 260 + .5)) * smoothstep(.55, .15, height[:, 0])   # thin cloud
    if not detail:
        bars = 1
    col = col * (1 - disc)[:, None] + (disc * (.55 + .45 * limb) * bars)[:, None] * fire
    glow = np.clip(d @ MOON / np.sqrt((d * d).sum(1)), 0, 1)
    col += (np.exp((glow - 1) * 260) * .16)[:, None] * np.array((.7, .8, 1.))
    return col


def draw_moon(img):
    r = .068
    mu, mv = MOON[0] / MOON[2], MOON[1] / MOON[2]
    x, y = (U - mu) / r, (V - mv) / r
    rr = x * x + y * y
    m = rr < 1
    z = np.sqrt(1 - rr[m])
    lambert = np.clip(-x[m] * .84 - y[m] * .42 - z * .22, 0, 1)   # a sphere, lit by the sun low on the left
    crater = fbm(x[m] * 2.2 + 7, y[m] * 2.2 + 3, 4)
    tone = np.clip(lambert * 2.4, 0, 1) * (1.15 - .75 * smoothstep(.48, .6, crater))
    img[m] = tone[:, None] * np.array((1.45, 1.08, .62)) + np.array((.055, .065, .13))


# -------------------------------------------------------------------- frame
def splat(img, pos, radius, color, power=1.):
    """Add a soft light (or puff) at a world position."""
    if pos[2] <= 1:
        return
    u, v = pos[0] / pos[2], (pos[1] - EYE) / pos[2]
    r = radius / pos[2]
    g = np.exp(-((U - u) ** 2 + (V - v) ** 2) / (r * r)) * power
    img += g[..., None] * np.array(color, np.float32)


def water(o, d, seas, rot, pos, p):
    """Find the sea surface along each ray, then light it."""
    a, b = seas
    down = -d[:, 1]
    top, bottom = 3.4, -3.4
    t0, t1 = (EYE - top) / down, np.minimum((EYE - bottom) / down, 5000)
    height = lambda t: a.heights(d[:, 0] * t, d[:, 2] * t) + b.heights(d[:, 0] * t, d[:, 2] * t)
    fade = 1 / (1 + (EYE / down / 260) ** 2)                      # far swell flattens out
    hit, last_t, last_gap = np.full(len(d), np.nan), t0, np.full(len(d), top)
    for i in range(1, 29):
        t = t0 + (t1 - t0) * i / 28
        gap = EYE - down * t - height(t) * fade
        cross = np.isnan(hit) & (gap <= 0)
        f = last_gap / (last_gap - gap + 1e-9)
        hit = np.where(cross, last_t + (t - last_t) * f, hit)
        last_t, last_gap = t, gap
    t = np.where(np.isnan(hit), EYE / down, hit)
    x, z = d[:, 0] * t, d[:, 2] * t

    foot = z * CW / SX / FOCAL * np.sqrt(np.maximum(z / EYE, 1))   # sample size on the water
    sa, sb = a.shade(x, z, foot), b.shade(x, z, foot)
    sx, sz = (sa[0] + sb[0]), (sa[1] + sb[1])
    var = sa[3] + sb[3] + .0012
    n = norm(np.stack([-sx, np.ones_like(sx), -sz], 1))
    view = norm(-d)
    cos = np.clip((n * view).sum(1), .02, 1)
    fresnel = .02 + .98 * (1 - cos) ** 5
    fresnel = fresnel / (1 + 2.2 * np.sqrt(var))                    # rough water reflects less at grazing

    r = 2 * cos[:, None] * n - view
    r[:, 1] = np.abs(r[:, 1]) + .25 * np.sqrt(var)
    mirror = sky(r, p, detail=False)
    # real reflections of the ship, traced from the wave facets
    where = np.flatnonzero((z < 125) & (np.abs(x - SHIP_POS[0]) < 75))
    spot = np.stack([x, EYE - down * t + .05, z], 1)
    st, part, sn, q = trace_ship(spot[where], r[where], rot, pos)
    on = part >= 0
    if on.any():
        mirror[where[on]] = shade_ship(part[on], sn[on], q[on], rot) * 1.7

    elev = EYE - down * t
    near = np.exp(-z / 60)
    deep = np.stack([.015 + .01 * near, .10 + .13 * near, .30 + .22 * near], 1)
    crest = np.clip((elev + .25) * .55, 0, 1) * np.clip(.35 - sz * 1.4, 0, 1)
    body = deep + crest[:, None] * np.array((.03, .72, .70)) * 1.3    # light through thin crests
    slant = np.clip(.95 - sz * 2.0 - sx * .7, .30, 2.1)[:, None]     # faces toward us catch the sky
    tint = np.exp(-z / 75)[:, None]                                # near water stains what it reflects
    mirror = mirror * (1 - tint + tint * np.array((.34, .74, 1.12)))
    body, mirror = body * slant, mirror * (.45 + .6 * slant)
    col = body * (1 - fresnel)[:, None] + mirror * np.clip(fresnel * 1.45 + .045, 0, 1)[:, None]

    # glitter: the chance that an unseen facet has just the right tilt to flash
    s2 = var * .5 + .0035
    for lamp, power, tone in ((MOON, .038, (1.35, .60, .16)), (SUN, .060, (1.75, .55, .10))):
        half = norm(view + lamp)
        ex, ez = -half[:, 0] / half[:, 1] - sx, -half[:, 2] / half[:, 1] - sz
        flash = np.exp(-(ex ** 2 + ez ** 2) / (2 * s2)) / (TAU * s2) * power
        flash = np.clip(flash * slant[:, 0], 0, 1)[:, None]
        col = col * (1 - .95 * flash) + flash * np.array(tone)

    # foam: folded crests, the line where hull meets sea, and the wake
    grain = fbm(x * .9, z * .9, 4)
    foam = smoothstep(.40, .02, sa[2]) * smoothstep(.36, .56, grain) * np.exp(-z / 170)
    local = (np.stack([x, 0 * x, z], 1) - pos) @ rot
    lx, lz = local[:, 0], np.abs(local[:, 2])
    beam = np.clip(np.minimum(7, (45 - lx) * .36), 0, 7)
    lap = np.exp(-np.clip(lz - beam, 0, 99) / 1.1) * (np.abs(lx) < 46)
    arm = np.exp(-((lz - 5 - (44 - lx) * math.tan(math.radians(19.47))) / 1.5) ** 2) \
        * (lx < 42) * np.exp(-np.clip(44 - lx, 0, 999) / 45)       # Kelvin's wake angle
    churn = np.exp(-(lz / 5.5) ** 2) * (lx < -44) * np.exp((lx + 44) / 50)
    foam += (lap * .8 + (arm + churn) * smoothstep(.34, .55, grain) * .8)
    foam = np.clip(foam, 0, 1)[:, None]
    col = col * (1 - foam) + foam * np.array((.42, .60, .98))
    haze = (1 - np.exp(-z / 900))[:, None]
    return t, col * (1 - haze) + haze * np.array((.72, .38, .26))


def buoyancy(seas):
    """Fit a plane to the water under the hull."""
    lx, lz = (g.ravel() for g in np.meshgrid(np.linspace(-42, 38, 24), np.linspace(-6, 6, 6)))
    c, s = math.cos(YAW), math.sin(YAW)
    wx, wz = SHIP_POS[0] + c * lx + s * lz, SHIP_POS[2] - s * lx + c * lz
    h = sum(sea.heights(wx, wz) for sea in seas)
    fit = np.linalg.lstsq(np.stack([np.ones_like(lx), lx, lz], 1), h, rcond=None)[0]
    return fit[0], math.atan(fit[1]) * 1.6, -math.atan(fit[2]) * .55


SEAS = None


def light(i):
    """The scene as linear light on the sample grid."""
    global SEAS
    if SEAS is None:
        SEAS = (Cascade(151., .86, 40., 1.15, 4), Cascade(31., .11, 7., .8, 9))
    p = i / FRAMES
    for sea in SEAS:
        sea.update(p * LOOP)
    heave, pitch, roll = buoyancy(SEAS)
    rot, pos = rotation(pitch, roll), SHIP_POS + (0, heave, 0)
    eye = np.array([0, EYE, 0])

    d = np.stack([U, V, np.ones_like(U)], -1).reshape(-1, 3)
    img = np.zeros((PH * PW, 3))
    up = d[:, 1] > -.0012
    img[up] = sky(d[up], p)
    picture = img.reshape(PH, PW, 3)
    draw_moon(picture)
    # smoke, lit by the glow, rolling off astern
    funnel = pos + rot @ np.array([-40.5, 28, 0])
    for j in range(46):
        k = (p + j / 46) % 1
        at = funnel + np.array([34 * k + 2.2 * math.sin(j * 2.4 + k * 5), 15 * k ** .7 + 1.8 * math.sin(j * 1.7), 6 * k])
        tint = np.array((.30, .17, .24)) * (1 - k) ** 1.2
        r = (1.0 + 4.4 * k) / at[2]
        veil = np.exp(-((U - at[0] / at[2]) ** 2 + (V - (at[1] - EYE) / at[2]) ** 2) / (r * r))
        picture *= (1 - .62 * (1 - k) ** .7 * veil)[..., None]
        splat(picture, at, .8 + 3.6 * k, tint, .16)

    depth = np.full(len(d), np.inf)
    depth[~up], img[~up] = water(eye, d[~up], SEAS, rot, pos, p)
    region = np.flatnonzero((np.abs(d[:, 0] - .02) < .66) & (d[:, 1] > -.30) & (d[:, 1] < .36))
    t, part, n, q = trace_ship(eye, d[region], rot, pos)
    seen = (part >= 0) & (t < depth[region])
    img[region[seen]] = shade_ship(part[seen], n[seen], q[seen], rot)
    # outline: a dark gap wherever the silhouette, a part or a face changes
    label = np.zeros(len(d), int)
    label[region[seen]] = 1 + part[seen] * 8 + (n[seen] @ np.array((1., 2., 4.)) + 3.5).round().astype(int) % 8
    label = label.reshape(PH, PW)
    ship = label > 0
    rim, crease = np.zeros_like(ship), np.zeros_like(ship)
    for dy, dx in [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (4, 0), (2, 2), (3, 1)]:
        for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            rim |= np.roll(ship, (dy * sy, dx * sx), (0, 1))
    crease |= (label != np.roll(label, 1, 1)) | (label != np.roll(label, 1, 0))
    around = smoothstep(.02, .5, soft(ship.astype(float), 9))
    picture[~ship & (V > 0)] *= (1 - .62 * around)[~ship & (V > 0)][:, None]
    picture[(rim & ~ship) & (V > -.075)] *= .10
    picture[crease & ship] *= .22
    zone = np.where(ship, 2, np.where(up.reshape(PH, PW), 0, 1))

    blink = .5 + .5 * math.cos(p * TAU * 3)
    for at, color, r, power in [((-31.8, 42.5, 0), (1, .12, .1), 1.5, 1.6 * blink ** 3),
                                ((41, 22.8, 0), (1, .62, .22), 1.3, 1.3), ((-31.8, 33, 9), (.2, 1, .5), 1.0, 1.1),
                                ((-31.8, 33, -9), (1, .2, .2), 1.0, 1.1)]:
        splat(picture, pos + rot @ np.array(at, float), r, color, power)
    return picture, zone, (heave, math.degrees(pitch), math.degrees(roll)), pos + rot @ np.array([29., 5.1, 7.])


# ------------------------------------------------------------------- glyphs
CHARS = [chr(c) for c in range(32, 127)]


def build_glyphs():
    small, shapes = [], []
    for ch in CHARS:
        big = Image.new("L", (CW * 8, CH * 8))
        ImageDraw.Draw(big).text((0, CH * 8 * .79), ch, font=ImageFont.truetype(MENLO, 106, index=1 if MENLO.endswith(".ttc") else 0),
                                 fill=255, anchor="ls")
        shapes.append(np.array(big.resize((SX, SY), Image.BOX), np.float32).ravel() / 255)
        small.append(np.array(big.resize((CW, CH), Image.LANCZOS), np.float32) / 255)
    return np.array(small), np.array(shapes)


MASKS, SHAPES = build_glyphs()
FULL = np.sort(SHAPES.mean(1))[-4]                              # the darkest ink a font can lay down
WORDS = [" .'`,:;-_~=+*^\"/\\()<>oxX%#@",                            # sky
         " .'`,-_~=+*^\"/\\()<>oO0%#@&",                              # sea
         " .'`,:;-_~=+*^\"/\\|()<>[]{}!?TLJYVXoOmwWMHUIl0#%@$&"]      # ship
ALLOWED = [np.array([CHARS.index(c) for c in w]) for w in WORDS]


def ramp(chars):
    index = np.array([CHARS.index(c) for c in chars])
    order = SHAPES[index].mean(1).argsort()
    return index[order], SHAPES[index[order]].mean(1)


RAMPS = [ramp(" .:;+*xoX%#@"), ramp(" .-~=+*%#@"), ramp(" .:=+*%#&@")]    # sky, sea, ship
GRAIN = np.random.default_rng(2).uniform(-.5, .5, ROWS * COLS)
STARS = np.random.default_rng(8)
STARS = [(int(STARS.integers(COLS)), int(STARS.integers(1, 17)), STARS.random(), int(STARS.integers(1, 4)))
         for _ in range(75)]


def to_cells(i):
    picture, zone, (heave, pitch, roll), plate = light(i)
    p = i / FRAMES
    # film-like response, then dissolve every edge into the page
    lit = 1 - np.exp(-picture * 1.55)
    ys, xs = np.linspace(0, 1, PH)[:, None], np.linspace(0, 1, PW)[None, :]
    edge = smoothstep(0, .05, xs) * smoothstep(0, .05, 1 - xs) * smoothstep(0, .035, ys) * smoothstep(.03, .17, 1 - ys)
    lit = lit * edge[..., None]

    patch = lit.reshape(ROWS, SY, COLS, SX, 3).swapaxes(1, 2).reshape(ROWS * COLS, SY * SX, 3)
    luma = patch @ np.array((.35, .50, .15))
    tone = np.clip(luma * 1.12, 0, 1) ** .80
    mean = tone.mean(1, keepdims=True)
    patch_std = tone.std(1)
    tone = np.clip(mean + (tone - mean) * 1.7, 0, 1)             # exaggerate structure inside the cell
    # closest glyph: |patch - shape|^2, with overall ink weighted extra
    want = tone * FULL * 1.25
    cost = (SHAPES ** 2).sum(1) - 2 * want @ SHAPES.T
    cost = cost + 34 * (want.mean(1, keepdims=True) - SHAPES.mean(1)) ** 2
    pick = np.zeros(len(cost), int)
    # flat patches have no shape to match: use a ramp that suits the material
    kind = zone.reshape(ROWS, SY, COLS, SX).swapaxes(1, 2).reshape(ROWS * COLS, -1)
    kind = np.array([(kind == j).sum(1) for j in range(3)]).argmax(0)
    for j, index in enumerate(ALLOWED):
        m = kind == j
        pick[m] = index[cost[np.ix_(m, index)].argmin(1)]
    flat = patch_std < np.array((.105, .085, .06))[kind]
    for j, (index, dens) in enumerate(RAMPS):
        m = flat & (kind == j)
        level = np.clip(mean[m, 0] + GRAIN[m] * (.10, .07, .03)[j], 0, 1) * dens[-1]
        pick[m] = index[np.abs(level[:, None] - dens[None]).argmin(1)]

    weight = luma[..., None] + 1e-4
    ink = (patch * weight).sum(1) / weight.sum(1)
    peak = ink.max(1, keepdims=True) + 1e-5
    value = np.clip(.40 + .75 * peak ** .8, 0, 1)                # ink stays vivid, density carries the light
    hue = ink / peak
    grey = hue.mean(1, keepdims=True)
    ink = np.clip(grey + (hue - grey) * 1.22, 0, 1) * value
    pick, ink = pick.reshape(ROWS, COLS), ink.reshape(ROWS, COLS, 3)

    def put(x, y, text, color):
        for j, ch in enumerate(text):
            if 0 <= x + j < COLS:
                pick[y, x + j], ink[y, x + j] = CHARS.index(ch), color

    for x, y, ph, speed in STARS:
        b = .5 + .5 * math.sin((p * speed + ph) * TAU)
        if mean[y * COLS + x, 0] < .42 \
                and math.hypot((x - COLS / 2 - MOON[0] / MOON[2] * FOCAL / CW) / 1.9,
                               y - HORIZON + MOON[1] / MOON[2] * FOCAL / CH) > 4:
            put(x, y, "*" if b > .75 else "+" if b > .45 else ".", (.55 + .45 * b, .6 + .4 * b, .8 + .2 * b))
    # her name on the bow, carried by the hull
    nx = int((plate[0] / plate[2] * FOCAL + COLS * CW / 2) / CW)
    ny = int(HORIZON - (plate[1] - EYE) / plate[2] * FOCAL / CH)
    put(nx - 1, ny, " F U N K T I O N ", (1., .74, .34))
    # instruments: what the simulation is doing right now
    dim, hot = (.30, .42, .60), (.45, .85, .95)
    put(4, ROWS - 3, "h(x,t) = SUM h0(k) exp i(k.x - wt)   w^2 = g|k|   F = F0 + (1-F0)(1-cos a)^5", dim)
    put(COLS - 62, ROWS - 3, f"heave {heave:+5.2f} m   pitch {pitch:+5.2f}   roll {roll:+5.2f}   t {p * LOOP:4.2f} s", hot)
    return pick.astype(np.uint8), ink.astype(np.float32)


# ------------------------------------------------------------------- output
LEVELS = 3                                                      # antialiasing steps per ink


def palette_from(inks, count=63):
    """A few k-means rounds: the inks this scene really uses."""
    rng = np.random.default_rng(1)
    pts = inks[rng.choice(len(inks), min(20000, len(inks)), replace=False)]
    centers = pts[rng.choice(len(pts), count, replace=False)]
    for _ in range(18):
        own = ((pts[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(count):
            if (own == j).any():
                centers[j] = pts[own == j].mean(0)
    return centers


def settle(cells, centers):
    """Hold a character while its replacement would look nearly the same: calmer and smaller."""
    apart = ((SHAPES[:, None] - SHAPES[None]) ** 2).sum(-1)
    heavy = np.abs(SHAPES.mean(1)[:, None] - SHAPES.mean(1)[None])
    out, last = [], None
    for lap in range(2):                                         # second lap settles the loop point
        out = []
        for pick, ink in cells:
            gap = ((ink[:, :, None] - centers) ** 2).sum(-1)
            own = gap.argmin(-1)
            if last is not None:
                p0, c0 = last
                old = np.take_along_axis(gap, c0[..., None], -1)[..., 0]
                own = np.where(old < gap.min(-1) + .022, c0, own)
                same = (apart[p0, pick] < .85) & (heavy[p0, pick] < .055)
                pick = np.where(same, p0, pick)
            last = (pick, own)
            out.append(last)
    return out


def compose(pick, own, centers):
    """Indexed image: colour 0 is the page, then LEVELS shades of every ink."""
    step = np.clip(np.rint(np.clip(MASKS, 0, 1) * LEVELS), 0, LEVELS).astype(np.uint8)
    cells = step[pick].astype(int)
    idx = np.where(cells > 0, own[..., None, None] * LEVELS + cells, 0)
    im = Image.fromarray(idx.swapaxes(1, 2).reshape(ROWS * CH, COLS * CW).astype(np.uint8), "P")
    pal = [PAGE]
    for c in centers:
        for s in range(1, LEVELS + 1):
            f = (s / LEVELS) ** .85
            pal.append(tuple(int(b * (1 - f) + min(v * 255, 255) * f) for b, v in zip(PAGE, c)))
    im.putpalette([v for c in pal for v in c])
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--frame", type=int, default=18)
    args = ap.parse_args()
    if args.still:
        cells = [to_cells(args.frame)]
    else:
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as pool:
            cells = list(pool.map(to_cells, range(FRAMES)))
    centers = palette_from(np.concatenate([k.reshape(-1, 3) for _, k in cells[::6]]))
    images = [compose(a, b, centers) for a, b in settle(cells, centers)]
    images[0 if args.still else args.frame].convert("RGB").save("abyss.png")
    if not args.still:
        images[0].save("abyss.gif", save_all=True, append_images=images[1:], duration=MS, loop=0, optimize=True)


if __name__ == "__main__":
    main()
