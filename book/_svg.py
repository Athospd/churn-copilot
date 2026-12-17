# Drawing helpers for the post's diagrams (house look: dark panels, pixel-ring borders, IBM Plex Mono + Silkscreen).
# Each Doc writes _<name>.html, and shot() screenshots it with headless Chrome into <name>.png next to this file.
import html, pathlib, subprocess

HERE = pathlib.Path(__file__).resolve().parent
CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe"
BG, PANEL, BAR, LINE = "#0b0d10", "#12161b", "#10141a", "#2a313a"
TEXT, HEAD, MUTED = "#cfd5dc", "#eef1f4", "#7c8692"
MINT, AMBER, PINK, SKY, LILAC = "#6ee7a0", "#f2b84b", "#ff7eb6", "#6cc4ff", "#b69cff"
CSS = """.lbl{font:600 24px 'IBM Plex Mono',monospace} .head{font:600 24px 'IBM Plex Mono',monospace}
.small{font:500 21px 'IBM Plex Mono',monospace} .note{font:500 18px 'IBM Plex Mono',monospace}
.big{font:600 30px 'IBM Plex Mono',monospace} .pix{font:18px Silkscreen,monospace} .title{font:64px Silkscreen,monospace} .code{font:600 56px 'IBM Plex Mono',monospace}"""


class Doc:
    def __init__(self, w, h):
        self.w, self.h, self.out = w, h, []
        self.rect(0, 0, w, h, BG)
        self.out.append('<pattern id="d" width="24" height="24" patternUnits="userSpaceOnUse">'
                        '<rect width="2" height="2" fill="rgba(255,255,255,.05)"/></pattern>')
        self.rect(0, 0, w, h, "url(#d)")

    def rect(self, x, y, w, h, c, extra=""):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" {extra}/>')

    def text(self, x, y, s, cls="small", fill=TEXT, anchor="start"):
        self.out.append(f'<text x="{x}" y="{y}" class="{cls}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(s))}</text>')

    def panel(self, x, y, w, h, label, accent):
        self.rect(x + 10, y + 10, w, h, "#000", 'opacity=".55"')
        self.rect(x - 4, y - 4, w + 8, h + 8, accent)
        self.rect(x, y, w, h, PANEL)
        self.rect(x, y, w, 50, BAR)
        for i, c in enumerate([PINK, AMBER, MINT]):
            self.rect(x + 20 + i * 24, y + 19, 12, 12, c)
        self.text(x + 104, y + 34, label, "lbl", accent)

    def box(self, x, y, w, h, accent, lines=(), head=None, fill=BAR, dashed=False):
        """A bordered box; head in the accent colour, then muted lines."""
        if dashed:
            self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{accent}" '
                            f'stroke-width="3" stroke-dasharray="10 8"/>')
        else:
            self.rect(x - 2, y - 2, w + 4, h + 4, accent)
            self.rect(x, y, w, h, fill)
        ty = y + 34
        if head:
            self.text(x + 16, ty, head, "head", accent)
            ty += 32
        for s in lines:
            note = s.startswith("~")  # "~text" = a muted note line
            self.text(x + 16, ty, s[1:] if note else s, "note" if note else "small", MUTED if note else TEXT)
            ty += 30

    def hline(self, x1, x2, y, c=MUTED, head=True, w=4):
        """Horizontal arrow from x1 to x2 (either direction)."""
        d = 1 if x2 > x1 else -1
        end = x2 - d * (14 if head else 0)
        self.rect(min(x1, end), y - w // 2, abs(end - x1), w, c)
        if head:
            self.out.append(f'<polygon points="{x2 - d * 16},{y - 10} {x2},{y} {x2 - d * 16},{y + 10}" fill="{c}"/>')

    def vline(self, x, y1, y2, c=MUTED, head=True, w=4):
        d = 1 if y2 > y1 else -1
        end = y2 - d * (14 if head else 0)
        self.rect(x - w // 2, min(y1, end), w, abs(end - y1), c)
        if head:
            self.out.append(f'<polygon points="{x - 10},{y2 - d * 16} {x},{y2} {x + 10},{y2 - d * 16}" fill="{c}"/>')

    def shot(self, name):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" shape-rendering="crispEdges">{"".join(self.out)}</svg>')
        page = ('<!DOCTYPE html><html><head><meta charset="utf-8"><link href="https://fonts.googleapis.com/css2?'
                'family=IBM+Plex+Mono:wght@500;600&family=Silkscreen&display=block" rel="stylesheet"><style>'
                f'html,body{{margin:0;background:{BG}}} svg{{display:block}} {CSS}</style></head><body>{svg}</body></html>')
        src = HERE / f"_{name}.html"
        src.write_text(page, encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", f"--window-size={self.w},{self.h}",
                        "--virtual-time-budget=6000", f"--screenshot={(HERE / f'{name}.png').as_posix()}",
                        "file:///" + src.as_posix()], check=True, capture_output=True)
        print("wrote", name + ".png")
