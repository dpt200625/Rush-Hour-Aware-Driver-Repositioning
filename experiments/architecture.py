"""Draws the flow and architecture figure as SVG. The weights are the fitted ones (exp11, 16-31 May)."""
import pandas as pd

from common import ROOT, TABLES

INK, SOFT, LINE, BLUE, ORANGE, WASH, WARM, GREY = "#1f2933", "#5f6b76", "#9aa5b1", "#2a78d6", "#eb6834", "#eaf2fc", "#fdf0ea", "#f3f5f7"
out = []


def text(x, y, s, size=13, color=INK, anchor="start", weight=400):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def box(x, y, w, h, fill, edge="none"):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{edge}" stroke-width="1.2"/>')


def path(d, color=LINE, width=1.6, fill="none", extra=""):
    out.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" {extra}/>')


def arrow(d, color=LINE):
    path(d, color, 1.8, extra=f'marker-end="url(#{"b" if color == BLUE else "g"})"')


def head(x, title, sub):
    text(x, 24, title, 15, weight=700)
    text(x, 42, sub, 12, SOFT)


head(20, "Known at time t", "platform trip records")
head(290, "What is different today", "now, against the usual level")
head(640, "Combine", "8 weights, one per term")
head(930, "Advise", "rank 8 zones")

# inputs
box(20, 60, 200, 104, WASH)
text(34, 82, "Trips under way", 14, BLUE, weight=700)
for y, d in ((104, 62), (120, 96), (136, 38)):
    path(f"M34 {y}H{34 + 132}", LINE, 1.2, extra='stroke-dasharray="3 3"')
    path(f"M34 {y}H{34 + d}", BLUE, 2.4)
    out.append(f'<circle cx="{34 + d}" cy="{y}" r="4.5" fill="{BLUE}"/>')
    out.append(f'<rect x="166" y="{y - 5}" width="10" height="10" fill="none" stroke="{INK}" stroke-width="1.3"/>')
text(34, 156, "destination and minutes so far", 11.5, SOFT)
box(20, 182, 200, 92, GREY)
text(34, 204, "Requests, drop-offs", 14, weight=700)
for i, h in enumerate((10, 16, 12, 20, 26, 22, 30, 34)):
    out.append(f'<rect x="{36 + 16 * i}" y="{250 - h}" width="10" height="{h}" fill="{ORANGE if i > 5 else LINE}"/>')
path("M34 236C70 234 110 230 166 226", INK, 1.4, extra='stroke-dasharray="4 3"')
text(34, 266, "last 4 hours and past 28 days", 11.5, SOFT)
box(20, 292, 200, 74, GREY)
text(34, 314, "50 ranker inputs", 14, weight=700)
text(34, 333, "history, recent counts, travel", 11.5, SOFT)
text(34, 349, "time, calendar, zone clusters", 11.5, SOFT)

# survival model
box(290, 60, 190, 104, WASH)
text(304, 82, "Survival model", 14, BLUE, weight=700)
path("M304 92V140H466", LINE, 1.2)
path("M372 114.5C384 121 394 126 408 130V140H372Z", "none", 0, "#9cc3f2")
path("M304 95C330 96 350 101 372 114.5C394 127 420 135 464 138", BLUE, 2.4)
text(304, 156, "chance to arrive in the window", 11.5, SOFT)
# surprises
box(290, 182, 190, 92, WARM)
text(304, 204, "Surprise", 14, ORANGE, weight=700)
text(304, 226, "now − usual for this hour", 13)
text(304, 246, "in units of the state's", 11.5, SOFT)
text(304, 262, "normal noise", 11.5, SOFT)
# tree head
box(510, 182, 92, 92, WARM)
text(556, 204, "Tree head", 14, ORANGE, "middle", 700)
for x0 in (524, 562):
    path(f"M{x0 + 13} 216L{x0 + 4} 232M{x0 + 13} 216L{x0 + 22} 232", INK, 1.2)
    for cx, cy in ((13, 216), (4, 232), (22, 232)):
        out.append(f'<circle cx="{x0 + cx}" cy="{cy}" r="3.4" fill="{ORANGE}"/>')
text(556, 262, "150 small trees", 11.5, SOFT, "middle")
# ranker
box(290, 292, 312, 74, GREY)
text(304, 314, "XGBoost ranker, frozen", 14, weight=700)
text(304, 333, "202 trees from the earlier stage", 11.5, SOFT)
text(304, 349, "used as it is, never refitted", 11.5, SOFT)

# weights
w = pd.read_csv(TABLES / "exp11_weights.csv").query("fitted_on == '16–31 May'").set_index("term")["weight"]
names = {"inflow_surprise": "arrivals", "head": "tree head", "drop_surprise_30": "drop-offs", "req_surprise_30": "requests, 30 min",
         "req_surprise_60": "requests, 60 min", "near_req_surprise": "nearby requests", "dest_hist_net": "28-day history", "frozen ranker": "ranker score"}
color = {"inflow_surprise": BLUE, "frozen ranker": SOFT, "dest_hist_net": SOFT}
box(640, 60, 232, 306, "#ffffff", LINE)
text(654, 82, "Conditional logit", 14, weight=700)
text(654, 101, "score = sum of weight × term", 12, SOFT)
zero = 800
path(f"M{zero} 114V318", LINE, 1)
for i, (key, label) in enumerate(names.items()):
    y = 128 + 25 * i
    c, end = color.get(key, ORANGE), zero + 36 * w[key]
    text(654, y + 4, label, 12)
    path(f"M{zero} {y}H{end:.1f}", c, 5)
    out.append(f'<text x="{end + (6 if w[key] >= 0 else -6):.1f}" y="{y + 4}" font-size="11.5" fill="{INK}" text-anchor="{"start" if w[key] >= 0 else "end"}">{f"{w[key]:+.2f}".replace("-", "−")}</text>')
text(654, 340, "Fitted once on 16–31 May", 11.5, SOFT)
text(654, 356, "More arrivals lower a zone", 11.5, BLUE)

# advice: the origin and its 7 nearest zones
cells = [(0, 0), (1, 0), (0.5, 0.87), (-0.5, 0.87), (-1, 0), (-0.5, -0.87), (0.5, -0.87), (1.5, 0.87)]
for i, (cx, cy) in enumerate(cells):
    x, y, r = 994 + 48 * cx, 180 + 48 * cy, 25
    points = " ".join(f"{x + r * a:.1f},{y + r * b:.1f}" for a, b in ((0, -1), (.866, -.5), (.866, .5), (0, 1), (-.866, .5), (-.866, -.5)))
    best = i == 6
    out.append(f'<polygon points="{points}" fill="{BLUE if best else "#ffffff" if i else "#dfe4e9"}" stroke="{BLUE if best else LINE}" stroke-width="1.4"/>')
text(1018, 142, "best", 12.5, "#ffffff", "middle", 700)
text(994, 184, "driver", 12, INK, "middle")
text(930, 290, "Zone most likely to have the", 12.5)
text(930, 307, "largest net demand, requests", 12.5)
text(930, 324, "minus freed drivers, in the", 12.5)
text(930, 341, "30 minutes after arrival", 12.5)

# flow
arrow("M220 112H283", BLUE)
arrow("M385 164V175", BLUE)
arrow("M220 228H283")
arrow("M220 329H283")
arrow("M480 228H503")
arrow("M602 228H633")
path("M495 228V170Q495 162 503 162H606", LINE, 1.8)
arrow("M606 162H633")
arrow("M602 329H633")
arrow("M872 180H912")

# timeline
text(20, 404, "Fitting and testing in time", 13, weight=700)
scale = lambda day: 20 + (day / 153) * 1050    # days since 1 March, to 31 July
for a, b, label, fill, ink in ((0, 31, "March: warm-up history", GREY, SOFT), (31, 69, "1 Apr – 8 May: tree head", WARM, ORANGE),
                               (76, 92, "16–31 May: weights", "#e3e7eb", INK), (92, 122, "June: test", WASH, BLUE), (122, 153, "July: fresh test", BLUE, "#ffffff")):
    box(round(scale(a) + 1, 1), 416, round(scale(b) - scale(a) - 2, 1), 28, fill)
    text(round((scale(a) + scale(b)) / 2, 1), 434, label, 11.5, ink, "middle", 700 if fill == BLUE else 400)

marks = "".join(f'<marker id="{i}" viewBox="0 0 8 8" refX="2" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="{c}"/></marker>' for i, c in (("g", LINE), ("b", BLUE)))
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1112 456" font-family="Arial, Helvetica, sans-serif"><title>Flow-balance adapter: flow and architecture</title>'
       f'<defs>{marks}</defs><rect width="1112" height="456" fill="#ffffff"/>{"".join(out)}</svg>')
(ROOT / "reports" / "p7_experiments" / "figures" / "architecture.svg").write_text(svg, encoding="utf-8")
