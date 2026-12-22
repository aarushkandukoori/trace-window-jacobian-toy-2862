"""Tiny standard-library PNG plotter, used only if matplotlib is unavailable.

Part of a toy illustration on synthetic data. It draws a plain grayscale
two-panel log-log line chart with a 3x5 pixel font, so the demo still writes
results/figure.png on a bare python3 with no extra packages.
"""

import math
import struct
import zlib

# 3x5 glyphs. Each digit is one row (top to bottom), bits 4/2/1 = left/mid/right.
_FONT = {
    "A": "25755", "B": "65656", "C": "34443", "D": "65556", "E": "74647",
    "F": "74644", "G": "34553", "H": "55755", "I": "72227", "J": "11152",
    "K": "55655", "L": "44447", "M": "57755", "N": "65555", "O": "25552",
    "P": "65644", "Q": "25563", "R": "65655", "S": "34216", "T": "72222",
    "U": "55557", "V": "55552", "W": "55775", "X": "55255", "Y": "55222",
    "Z": "71247", "0": "75557", "1": "26227", "2": "61247", "3": "61216",
    "4": "55711", "5": "74616", "6": "34652", "7": "71222", "8": "25252",
    "9": "25316", " ": "00000", ".": "00002", ",": "00024", "(": "12221",
    ")": "42224", "-": "00700", "=": "07070", "/": "11244", ":": "02020",
    "+": "02720", "%": "51245",
}


def text_width(s, scale=2):
    """Pixel width of a string in the 3x5 font."""
    return len(s) * 4 * scale


class Canvas:
    """Grayscale pixel canvas (0 = black, 255 = white)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def fill(self, x0, y0, x1, y1, v=0):
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                self.set(x, y, v)

    def line(self, x0, y0, x1, y1, v=0, width=1, dash=0):
        """Straight line. dash > 0 gives on/off segments of that length."""
        n = int(max(abs(x1 - x0), abs(y1 - y0), 1))
        for k in range(n + 1):
            if dash and (k // dash) % 2 == 1:
                continue
            xi = int(round(x0 + (x1 - x0) * k / n))
            yi = int(round(y0 + (y1 - y0) * k / n))
            for dx in range(width):
                for dy in range(width):
                    self.set(xi + dx - width // 2, yi + dy - width // 2, v)

    def marker(self, x, y, kind, v=0, s=4):
        """Filled or hollow square marker centred at (x, y)."""
        x, y = int(round(x)), int(round(y))
        if kind == "filled":
            self.fill(x - s, y - s, x + s, y + s, v)
            return
        self.fill(x - s, y - s, x + s, y + s, 255)
        self.line(x - s, y - s, x + s, y - s, v)
        self.line(x - s, y + s, x + s, y + s, v)
        self.line(x - s, y - s, x - s, y + s, v)
        self.line(x + s, y - s, x + s, y + s, v)

    def text(self, x, y, s, v=0, scale=2):
        """Draw upper-cased text with its top-left corner at (x, y)."""
        x, y = int(round(x)), int(round(y))
        for ch in s.upper():
            glyph = _FONT.get(ch, "00000")
            for row in range(5):
                bits = int(glyph[row])
                for col in range(3):
                    if bits & (4 >> col):
                        xa, ya = x + col * scale, y + row * scale
                        self.fill(xa, ya, xa + scale - 1, ya + scale - 1, v)
            x += 4 * scale

    def save(self, path):
        """Write an 8-bit grayscale PNG."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            body = tag + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                     + chunk(b"IDAT", zlib.compress(raw, 9))
                     + chunk(b"IEND", b""))


def _panel(cv, box, xs, ys_list, styles, refs, vline_x, title, ylabel, xlabel):
    """One log-log panel with ticks, curves, reference lines and labels."""
    left, top, right, bottom = box
    lx = [math.log10(v) for v in xs]
    ly = [math.log10(max(v, 1e-300)) for ys in ys_list for v in ys]
    ly += [math.log10(max(v, 1e-300)) for v in refs]
    x0, x1 = min(lx), max(lx)
    padx = 0.05 * (x1 - x0)
    x0, x1 = x0 - padx, x1 + padx
    lo, hi = min(ly), max(ly)
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5, hi + 0.5
    pady = 0.08 * (hi - lo)
    y0, y1 = lo - pady, hi + pady

    def px_x(v):
        return left + (math.log10(v) - x0) / (x1 - x0) * (right - left)

    def px_y(v):
        lv = math.log10(max(v, 1e-300))
        return bottom - (lv - y0) / (y1 - y0) * (bottom - top)

    for a, b, c, e in ((left, top, right, top), (left, bottom, right, bottom),
                       (left, top, left, bottom), (right, top, right, bottom)):
        cv.line(a, b, c, e, 0)
    for v in xs:
        p = px_x(v)
        lab = str(v)
        cv.line(p, bottom, p, bottom + 5, 0)
        cv.text(p - text_width(lab) / 2, bottom + 9, lab)
    for k in range(5):
        val = 10 ** (lo + k * (hi - lo) / 4)
        p = px_y(val)
        lab = "%.2g" % val
        cv.line(left - 5, p, left, p, 0)
        cv.text(left - 8 - text_width(lab), p - 5, lab)
    vx = px_x(vline_x)
    cv.line(vx, top, vx, bottom, 150, 1, 3)
    for ref, (g, _, _) in zip(refs, styles):
        cv.line(left, px_y(ref), right, px_y(ref), g, 1, 2)
    for ys, (g, dash, kind) in zip(ys_list, styles):
        pts = [(px_x(a), px_y(b)) for a, b in zip(xs, ys)]
        for p, q in zip(pts, pts[1:]):
            cv.line(p[0], p[1], q[0], q[1], g, 2, dash)
        for p in pts:
            cv.marker(p[0], p[1], kind, g)
    cv.text(left, top - 42, title)
    cv.text(left, top - 22, ylabel)
    cv.text((left + right) / 2 - text_width(xlabel) / 2, bottom + 30, xlabel)


def draw_fallback(path, windows, curves, refs, d, title):
    """Draw the two-panel figure (900 x 600 px) without matplotlib."""
    cv = Canvas(900, 600)
    cv.text(20, 14, title)
    styles = [(0, 0, "filled"), (110, 6, "hollow")]   # gray, dash, marker
    xlabel = "WINDOW W (LAST W EVALUATIONS)"
    _panel(cv, (100, 100, 440, 490), windows, [c[1] for c in curves], styles,
           [], d + 1, "JACOBIAN FIT QUALITY", "MEDIAN REL. JACOBIAN ERROR",
           xlabel)
    _panel(cv, (560, 100, 880, 490), windows, [c[2] for c in curves], styles,
           refs, d + 1, "DAMPED GN STEP FROM THE FIT",
           "MEDIAN F AFTER / F BEFORE", xlabel)
    for (label, _, _), (g, dash, kind), xo in zip(curves, styles, (100, 360)):
        cv.line(xo, 545, xo + 40, 545, g, 2, dash)
        cv.marker(xo + 20, 545, kind, g)
        cv.text(xo + 50, 540, label)
    cv.text(100, 572, "DOTTED HORIZONTAL: SAME STEP WITH EXACT JACOBIAN. "
                      "DOTTED VERTICAL: W = D+1")
    cv.save(path)
