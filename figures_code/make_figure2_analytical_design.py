"""Figure 2 · Analytical design: the records, the comparability gate, the descriptive outputs, the environmental context,
the hypotheses H1-H3 and the tests proposed for them. A diagram; it reads no data.
Usage: python make_figure2_analytical_design.py <out_dir>
"""
import textwrap, pathlib, asyncio

HERE = pathlib.Path(__file__).resolve().parent
import sys
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "figures"; OUT.mkdir(parents=True, exist_ok=True)

W, H = 1800, 2500
FONT = "Arial, Liberation Sans, Helvetica, sans-serif"   # the journal font; Liberation Sans renders it where Arial is absent
COL = {"A": "#8a6a3d", "B": "#2f6fb3", "C": "#d9731c", "ink": "#1f2328", "mute": "#6b7280", "line": "#8b939e",
       "gate": "#f3f4f6", "desc": "#eef2f7", "ctx": "#eaf4ec", "ctxline": "#3a8f4e", "hyp": "#f1ecf8", "hypline": "#6b3fd1",
       "test": "#e8f4f6", "testline": "#1d7f8c", "paper": "#ffffff"}

svg = []
def add(s): svg.append(s)
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def wrap(s, width):
    out = []
    for para in s.split("\n"):
        out += textwrap.wrap(para, width) or [""]
    return out

def text_block(x, y, lines, size=21, color=COL["ink"], weight="normal", anchor="start", lh=1.28, style="normal"):
    """draw lines starting with baseline at y; returns the y after the block"""
    for i, ln in enumerate(lines):
        add(f'<text x="{x}" y="{y + i * size * lh:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{color}" text-anchor="{anchor}">{esc(ln)}</text>')
    return y + len(lines) * size * lh

def box(x, y, w, h, title, body, fill="#fff", stroke=COL["line"], tcol=COL["ink"], dash=None, tsize=24, bsize=21, chars=None, accent=None, rx=10):
    """title left-aligned, body centred"""
    d = ' stroke-dasharray="8 6"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2"{d}/>')
    if accent:
        add(f'<rect x="{x}" y="{y}" width="10" height="{h}" rx="5" fill="{accent}"/>')
    pad = 24 if accent else 18
    inner = w - pad - 16
    cw = chars or int(inner / (bsize * 0.5))
    yy = y + 18 + tsize * 0.9
    if title:
        yy = text_block(x + pad, yy, wrap(title, int(inner / (tsize * 0.53))), size=tsize, weight="bold", color=tcol)
        yy += 8
    if body:
        text_block(x + pad + inner / 2, yy, wrap(body, cw), size=bsize, color=COL["ink"], anchor="middle")

def arrow(x1, y1, x2, y2, color=COL["line"], dash=None):
    d = ' stroke-dasharray="7 6"' if dash else ""
    add(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="2.2" fill="none" marker-end="url(#ah)"{d}/>')

def elbow(x1, y1, x2, y2, ymid, color=COL["line"]):
    add(f'<path d="M{x1},{y1} L{x1},{ymid} L{x2},{ymid} L{x2},{y2}" stroke="{color}" stroke-width="2.2" fill="none" marker-end="url(#ah)"/>')

def stage(y, label, h):
    """left margin label; a parenthetical '(Phase …)' goes on its own line below the main words"""
    add(f'<rect x="20" y="{y}" width="8" height="{h}" rx="4" fill="#d6dae0"/>')
    main, paren = label, None
    if "(" in label:
        main, paren = label.split("(", 1); paren = "(" + paren
    lines = wrap(main.strip(), 14) + ([paren.strip()] if paren else [])
    yy = y + 26
    for ln in lines:
        add(f'<text x="40" y="{yy}" font-family="{FONT}" font-size="17" font-weight="bold" fill="{COL["mute"]}" letter-spacing="0.2">{esc(ln.upper())}</text>')
        yy += 25

# ------------------------------------------------------------------ canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
add('<defs><marker id="ah" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L10,5 L0,10 z" fill="#8b939e"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="{COL["paper"]}"/>')

X0, X1 = 218, 1780
XC = (X0 + X1) / 2
GAP_ROW = 92          # vertical space between rows (arrows live here)

# ---- question
qx, qw = 360, 1260
box(qx, 30, qw, 96, "", "", fill="#fff", stroke=COL["ink"], rx=14)
text_block(qx + qw / 2, 70, ["When does airborne grass (Poaceae) pollen occur in Curitiba,"], size=26, weight="bold", anchor="middle")
text_block(qx + qw / 2, 106, ["and what would it take to say whether that has changed?"], size=26, weight="bold", anchor="middle")

# ---- records
ry, rh, rw, gap = 190, 250, 505, 30
stage(ry, "Records", rh)
rx = [X0, X0 + rw + gap, X0 + 2 * (rw + gap)]
recs = [
    ("1981–1982 · Durham gravimetric slide", "Deposition, grains cm⁻² (exposure period to be confirmed). Hospital de Clínicas, 16th-floor terrace (city centre). Values read from a published figure (two per month); maximum reported in the second half of November (114 grains cm⁻²). Original table requested.", COL["A"]),
    ("2018 · Hirst-type volumetric trap", "Concentration, grains m⁻³. Centro Politécnico rooftop (UFPR), 25 m. 222 sampled days, 120 with no Poaceae grain on the traverse; daily maximum 27 grains m⁻³ in August and September. Monthly means read from a figure (maximum in February); daily sheet requested.", COL["B"]),
    ("Aug 2023 – Jul 2024 · same Hirst trap, same site", "Concentration, grains m⁻³, from the campaign file. Monthly means: September 7.8, March 6.1, August 6.0. One central traverse per daily sample (1.54 % of the tape; 1 grain = 4.501 grains m⁻³). Raw counts and valid days per month to be tabulated (Table S3).", COL["C"]),
]
for (t, b, c), x in zip(recs, rx):
    box(x, ry, rw, rh, t, b, accent=c, tsize=22, bsize=19)
bus_y = ry + rh + 44
for x in rx:
    arrow(x + rw / 2, ry + rh, x + rw / 2, bus_y - 4)
add(f'<path d="M{rx[0] + rw/2},{bus_y} L{rx[2] + rw/2},{bus_y}" stroke="{COL["line"]}" stroke-width="2.2" fill="none"/>')

# ---- comparability gate
gcx, ghw, ghh = XC, 420, 78
gcy = bus_y + 40 + ghh
stage(bus_y + 20, "Comparability gate", 2 * ghh + 40 + 150)
arrow(XC, bus_y, XC, gcy - ghh - 2)
add(f'<polygon points="{gcx},{gcy-ghh} {gcx+ghw},{gcy} {gcx},{gcy+ghh} {gcx-ghw},{gcy}" fill="{COL["gate"]}" stroke="{COL["ink"]}" stroke-width="2"/>')
text_block(gcx, gcy - 16, ["Same physical quantity? Same site and height?"], size=21, weight="bold", anchor="middle")
text_block(gcx, gcy + 14, ["Same instrument and counting scheme?"], size=21, weight="bold", anchor="middle")
by, bh = gcy + ghh + 60, 150
box(X0, by, 660, bh, "No · 1981–82 against 2018 and 2023–24",
    "Only timing is compared (month and position in the season). No amplitude, no trend, no attribution of cause. Historical values stay in their own units.", fill="#fff", stroke=COL["A"], tsize=22, bsize=19)
box(X1 - 660, by, 660, bh, "Same nominal protocol · 2018 against 2023–24",
    "Same trap, site, height and single-traverse scheme. Calibration and counting coverage unknown. Descriptive comparison only: timing and the order of the reported monthly means.", fill="#fff", stroke=COL["C"], tsize=22, bsize=19)
elbow(gcx - ghw, gcy, X0 + 330, by, gcy)
add(f'<text x="{(gcx - ghw + X0 + 330)/2}" y="{gcy - 12}" font-family="{FONT}" font-size="20" font-style="italic" fill="{COL["mute"]}" text-anchor="middle">no</text>')
elbow(gcx + ghw, gcy, X1 - 330, by, gcy)
add(f'<text x="{(gcx + ghw + X1 - 330)/2}" y="{gcy - 12}" font-family="{FONT}" font-size="20" font-style="italic" fill="{COL["mute"]}" text-anchor="middle">nominally</text>')

# ---- descriptive outputs
dy = by + bh + GAP_ROW; dh = 190
stage(dy, "Descriptive outputs", dh)
box(X0, dy, X1 - X0, dh, "", "", fill=COL["desc"], stroke="#c7d0dc")
cols = [
    ("Figure 3", "The three records and the greenness calendar on one January–December axis; zeros and absences distinguished; year and unit per panel."),
    ("Table S3", "Monthly means and sampling coverage; valid days and grains counted per month await the daily sheets, so Poisson intervals are scenarios under complete coverage."),
    ("Hospital admissions", "SIH/SUS, same twelve months: juxtaposed only, since one annual cycle cannot separate pollen from shared seasonality. Retention under discussion."),
]
cw = (X1 - X0 - 30) / 5                      # column width of the context tier
cwd = (X1 - X0 - 30) / len(cols)             # column width of the outputs tier (completed outputs only; proposed analyses sit in the last tier)
for i, (t, b) in enumerate(cols):
    x = X0 + 15 + i * cwd
    box(x + 6, dy + 16, cwd - 12, dh - 32, t, b, fill="#fff", stroke="#c7d0dc", dash=(t == "Hospital admissions"), tsize=20, bsize=17)
arrow(X0 + 330, by + bh, X0 + 330, dy)
arrow(X1 - 330, by + bh, X1 - 330, dy)

# ---- environmental context
cy_ = dy + dh + GAP_ROW; ch = 318
stage(cy_, "Environmental context", ch)
box(X0, cy_, X1 - X0, ch, "", "", fill=COL["ctx"], stroke=COL["ctxline"])
ctx = [
    ("Source area", "MapBiomas Collection 11, 1985–2024: grassland, pasture and mosaic of uses within 1, 5, 10 and 25 km of each site; transitions to urban."),
    ("Greenness calendar", "MOD13Q1 EVI of the mapped grass, 2001–2024: green-up, 75 %, peak, senescence, dormancy; MCD12Q2 cross-check; Sentinel-2 in the campaign years: 10 m near field (1–2 km) vs grass at 5–10 km."),
    ("Weather and climate", "ERA5-Land anomalies (1991–2020, 1961–1990), INMET A807 for hot days and thermal time, CHIRPS rain ranks, RONI."),
    ("1981–82 proxies", "ERA5-Land and CHIRPS for the Durham year; GIMMS NDVI (8 km) and Landsat MSS scenes; no 250 m greenness exists for that year."),
    ("Air quality", "SISAM reanalysis PM2.5, O3, NO2 (2010–2025) and TROPOMI NO2 columns (2018–2024), as context only."),
]
for i, (t, b) in enumerate(ctx):
    x = X0 + 15 + i * cw
    box(x + 6, cy_ + 16, cw - 12, ch - 92, t, b, fill="#fff", stroke="#bcd9c2", tsize=20, bsize=17)
text_block(XC, cy_ + ch - 44, wrap("Context, not cause: few discontinuous campaign years, landscapes of 160–399 pixels, monthly pollen in two of the three campaigns. The layers show where the pollen windows fall on the grass calendar and frame the hypotheses below; they test none of them.", 140), size=17.5, style="italic", color="#2b6b3a", anchor="middle")
arrow(XC, dy + dh, XC, cy_)

# ---- hypotheses
hy = cy_ + ch + GAP_ROW; hh = 175
stage(hy, "Hypotheses", hh)
hw = (X1 - X0 - 2 * gap) / 3
hyps = [
    ("H1 · Antecedent warmth advances flowering", "Warm winters and springs (thermal time, hot days, minimum temperature) bring the main Poaceae release forward within the same species."),
    ("H2 · Source composition changed", "Cool-season (C3) grasses, lawns and verges inside the city, with mowing and land conversion, now dominate the sampled pollen; mapped grassland, pasture and mosaic of uses within 10 km fell 61–74 % (69–84 % without mosaic)."),
    ("H3 · Transport and sampling", "Regional transport, height and the single-traverse scheme shape what the rooftop trap records; the historical Durham slide saw a different population."),
]
for i, (t, b) in enumerate(hyps):
    x = X0 + i * (hw + gap)
    box(x, hy, hw, hh, t, b, fill=COL["hyp"], stroke=COL["hypline"], tsize=20, bsize=17)
arrow(XC, cy_ + ch, XC, hy)

# ---- tests
ty = hy + hh + GAP_ROW; th = 262
stage(ty, "Tests (proposed)", th)
box(X0, ty, X1 - X0, th, "", "", fill=COL["test"], stroke=COL["testline"])
tests = [
    ("Daily series → season metrics", "start, peak and end by the percentage and EAACI rules; early-season share F; they need the daily sheets (all)"),
    ("Daily count models", "Poisson / negative binomial with antecedent Tmin, day of year, rain, wind: the response to weather within a season"),
    ("Recount ≥ 10 % of the tape", "30–40 stored slides, blind, stratified by month; ratio recount / traverse (H3, all absolute values)"),
    ("Durham–Hirst co-location", "one season, both samplers side by side; both sites in one season; a trap near the ground (H3)"),
    ("Flowering survey", "weekly phenology of marked grass individuals, urban lawns and verges vs peri-urban pasture (H2)"),
    ("Pollen metabarcoding", "taxa behind the Aug–Sep and Feb–Apr windows; C3 vs C4 share (H2)"),
    ("Continued monitoring", "many seasons at the fixed site: season start against pre-season warmth (H1); the only route to trend"),
]
n = len(tests); cwt = (X1 - X0 - 30) / n
for i, (t, b) in enumerate(tests):
    x = X0 + 15 + i * cwt
    box(x + 5, ty + 16, cwt - 10, th - 32, t, b, fill="#fff", stroke="#b8d8dc", tsize=18, bsize=16)
arrow(XC, hy + hh, XC, ty)

H_used = ty + th + 30
assert H_used <= H, H_used
add('</svg>')
(OUT / "Figure2_analytical_design.svg").write_text("\n".join(svg).replace(f'height="{H}" viewBox="0 0 {W} {H}"', f'height="{H_used}" viewBox="0 0 {W} {H_used}"'), encoding="utf-8")
H = H_used

async def render():
    from playwright.async_api import async_playwright
    html = f'<html><body style="margin:0;background:#fff">{(OUT / "Figure2_analytical_design.svg").read_text(encoding="utf-8")}</body></html>'
    (OUT / "_fig3.html").write_text(html, encoding="utf-8")
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": W, "height": H}, device_scale_factor=2)
        await pg.goto((OUT / "_fig3.html").resolve().as_uri())
        await pg.screenshot(path=str(OUT / "Figure2_analytical_design.png"), full_page=True)
        await pg.pdf(path=str(OUT / "Figure2_analytical_design.pdf"), width=f"{W/10}mm", height=f"{H/10}mm", print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        await b.close()
asyncio.run(render())
print("ok", W, H, "mm:", W / 10, H / 10)
