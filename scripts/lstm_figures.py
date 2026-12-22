"""Draw the six LSTM and GRU figures of book/rnn/lstm_gru.md as SVG files.

Run from the root of the repository, giving the output folder:

    python scripts/lstm_figures.py book/figures

Only the Python standard library is needed.
"""
import re, sys, pathlib
OUT = pathlib.Path(sys.argv[1])
INK, GREY, LIGHT = "#243447", "#536475", "#a9b4bf"
HID, INP, CEL, WGT, GRD = "#6f1d77", "#0076c2", "#1b7f4b", "#ec6842", "#c0301c"
WFILL, BODY = "#fbe1d8", "#f5f7f9"
SERIF = "Cambria, 'Times New Roman', Times, serif"

def markers():
    o = []
    for k, c in dict(ink=INK, hid=HID, inp=INP, cel=CEL, grd=GRD).items():
        o.append(f'<marker id="{k}" markerWidth="9" markerHeight="9" refX="7" refY="4" viewBox="0 0 8 8" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 8 4 0 8Z" fill="{c}"/></marker>')
    o.append(f'<marker id="big" markerWidth="15" markerHeight="15" refX="6" refY="4" viewBox="0 0 8 8" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 8 4 0 8Z" fill="{GRD}"/></marker>')
    return "<defs>" + "".join(o) + "</defs>"

def svg(name, w, h, title, desc, body):
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc" font-family="Arial, Helvetica, sans-serif">\n'
        f'<title id="title">{title}</title>\n<desc id="desc">{desc}</desc>\n{markers()}\n<rect width="{w}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")

def path(d, c=INK, w=1.8, m=None, extra=""):
    mk = f' marker-end="url(#{m})"' if m else ""
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"{mk} {extra}/>'

def text(x, y, s, size=14, c=INK, anchor="middle", bold=False):
    b = ' font-weight="bold"' if bold else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{c}"{b}>{s}</text>'

def sym(x, y, base, sup="t", c=INK, size=17, anchor="middle", tilde=False):
    """Bold symbol with a superscript in brackets, as in the text of the page."""
    sup = sup.replace("t", '<tspan font-style="italic">t</tspan>').replace("T", '<tspan font-style="italic">T</tspan>')
    out = (f'<text x="{x}" y="{y}" font-family="{SERIF}" font-size="{size}" text-anchor="{anchor}" fill="{c}">'
           f'<tspan font-weight="bold">{base}</tspan><tspan dy="-{size*.38:.1f}" font-size="{size*.68:.1f}">({sup})</tspan></text>')
    if tilde:  # drawn, because combining characters depend on the font
        assert anchor == "start"
        out += path(f"M{x-.6} {y-size*.66:.1f} q2 -3 4 -1.2 t4 -1.2", c, 1.3)
    return out

def layer(x, y, s, w=34, h=25):
    return (f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" rx="3" fill="{WFILL}" stroke="{WGT}" stroke-width="1.8"/>'
            + (f'<text x="{x}" y="{y+5.5}" font-family="{SERIF}" font-style="italic" font-size="18" text-anchor="middle" fill="{INK}">σ</text>' if s == "σ" else text(x, y+5, s, 14)))

def op(x, y, s, r=10.5):
    if s == "×": g = path(f"M{x-4.2} {y-4.2} l8.4 8.4 m0 -8.4 l-8.4 8.4", INK, 1.8)
    elif s == "+": g = path(f"M{x-5.5} {y} h11 M{x} {y-5.5} v11", INK, 1.8)
    elif s == "tanh": return f'<ellipse cx="{x}" cy="{y}" rx="20" ry="11" fill="white" stroke="{INK}" stroke-width="1.5"/>' + text(x, y+4.3, "tanh", 12.5)
    else: g = text(x, y+4.5, s, 13)
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="{INK}" stroke-width="1.5"/>' + g

def dot(x, y, c): return f'<circle cx="{x}" cy="{y}" r="3" fill="{c}"/>'
def body(x, y, w, h): return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{BODY}" stroke="{LIGHT}" stroke-width="1.5"/>'
def move(x, y, parts): return f'<g transform="translate({x} {y})">' + "".join(parts) + "</g>"

# ---------------------------------------------------------------- LSTM cell
LW, LH, YS, YL, YH = 250, 222, 38, 148, 192
XF, XI, XC, XQ, XO = 52, 94, 139, 184, 222

def lstm(on=None, names=True, tin=30, tout=34, xlen=30):
    """One LSTM cell. `on` lists the active parts; the others are faded."""
    P = []
    def add(keys, *parts):
        act = on is None or any(k in on for k in keys.split())
        P.append("".join(parts) if act else f'<g opacity="0.16">{"".join(parts)}</g>')
    add("s", path(f"M{-tin} {YS} H{LW+tout}", CEL, 2.6, "cel"))
    # faded lines first, so that the active ones stay on top
    add("q out3", path(f"M{XC} {YH} H{XQ} V{YL+13}", HID, 1.8, "hid"))
    add("i q", path(f"M{XF} {YH} H{XC}", HID, 1.8))
    add("i", path(f"M{XI} {YH} V{YL+13}", HID, 1.8, "hid"), path(f"M{XC} {YH} V{YL+13}", HID, 1.8, "hid"))
    add("f i q", path(f"M{-tin} {YH} H{XF}", HID, 1.8))
    add("f", path(f"M{XF} {YH} V{YL+13}", HID, 1.8, "hid"))
    add("f i q", path(f"M26 {LH+xlen} V{YH}", INP, 1.8), dot(26, YH, INP))
    add("f s", path(f"M{XF} {YL-13} V{YS+11}", INK, 1.8, "ink"))
    add("i s", path(f"M{XI} {YL-13} V92 H{XC-11}", INK, 1.8, "ink"), path(f"M{XC} {YL-13} V103", INK, 1.8, "ink"))
    add("s", path(f"M{XC} 81 V{YS+11}", INK, 1.8, "ink"))
    add("q", path(f"M{XQ} {YL-13} V112 H{XO-11}", INK, 1.8, "ink"),
        path(f"M{XO} {YS} V61", CEL, 1.8), dot(XO, YS, CEL), path(f"M{XO} 83 V101", INK, 1.8, "ink"),
        path(f"M{XO} 123 V{YH} H{LW+tout}", HID, 1.8, "hid"))
    add("f", layer(XF, YL, "σ")); add("i", layer(XI, YL, "σ"), layer(XC, YL, "tanh", 42)); add("q", layer(XQ, YL, "σ"))
    add("s", op(XF, YS, "×"), op(XC, YS, "+")); add("s", op(XC, 92, "×"))
    add("q", op(XO, 72, "tanh"), op(XO, 112, "×"))
    if names:
        add("f s", sym(XF-5, 112, "f", anchor="end")); add("i s", sym(XI-4, 116, "i", anchor="end"))
        add("i s", sym(XC+7, 122, "s", anchor="start", tilde=True)); add("q", sym(XQ-3, 104, "q", anchor="middle"))
    return P

def io(on=None, prev="t−1", cur="t", tin=30, tout=34, xlen=30):
    P = []
    def add(keys, s): P.append(s if on is None or any(k in on for k in keys.split()) else f'<g opacity="0.25">{s}</g>')
    add("s", sym(-tin-4, YS+6, "s", prev, CEL, anchor="end")); add("s", sym(LW+tout+5, YS+6, "s", cur, CEL, anchor="start"))
    add("f i q", sym(-tin-4, YH+6, "h", prev, HID, anchor="end")); add("q", sym(LW+tout+5, YH+6, "h", cur, HID, anchor="start"))
    add("f i q", sym(26, LH+xlen+18, "x", cur, INP))
    return P

def legend(x, y, items, size=14):
    P = []
    for kind, label, w in items:
        if kind == "layer": P.append(f'<rect x="{x}" y="{y-9}" width="24" height="18" rx="3" fill="{WFILL}" stroke="{WGT}" stroke-width="1.8"/>'); dx = 32
        elif kind == "op": P.append(f'<circle cx="{x+10}" cy="{y}" r="9" fill="white" stroke="{INK}" stroke-width="1.5"/>'); dx = 27
        elif kind == "grad": P.append(path(f"M{x+34} {y} H{x+4}", GRD, 4, "big")); dx = 42
        P.append(text(x+dx, y+5, label, size, INK, "start")); x += w
    return P

# ---------------------------------------------------------------- 1. gradient, simple RNN
RW, RH, RY = 150, 118, 52
def rnn(tin=30, tout=34, xlen=30):
    return [path(f"M{-tin} {RY} H{RW/2-23}", HID, 2.2, "hid"), path(f"M{RW/2+21} {RY} H{RW+tout}", HID, 2.2, "hid"),
            path(f"M26 {RH+xlen} V{RY}", INP, 1.8), dot(26, RY, INP), layer(RW/2, RY, "tanh", 42)]

def loss(x, y, c=INK): return f'<circle cx="{x}" cy="{y}" r="16" fill="white" stroke="{c}" stroke-width="1.8"/><text x="{x}" y="{y+6}" font-family="{SERIF}" font-style="italic" font-size="18" text-anchor="middle" fill="{c}">L</text>'

STEPS = ["T−2", "T−1", "T"]
def fig_rnn():
    x0, y0, gap = 84, 14, 62; B = []
    for k, s in enumerate(STEPS):
        x = x0 + k*(RW+gap); last = k == 2
        B += [move(x, y0, [body(0, 0, RW, RH)] + rnn(tin=62 if k else 30, tout=0 if not last else 50) + [sym(26, RH+48, "x", s, INP)])]
        B.append(sym(x+RW+(gap/2 if not last else 24), y0+RY-11, "h", s, HID))
    B.append(sym(x0-34, y0+RY+6, "h", "T−3", HID, anchor="end"))
    xl = x0+3*RW+2*gap+68; B.append(loss(xl, y0+RY))
    y = y0+RY+27
    # the arrow becomes thinner each time it crosses a tanh layer
    cuts = [xl] + [x0+k*(RW+gap)+RW/2 for k in (2, 1, 0)] + [x0-28]
    for i, w in enumerate([9, 5.5, 3, 1.4]):
        a, b = cuts[i], cuts[i+1]
        B.append(path(f"M{a-(0 if i else 0)} {y} H{b+(9 if i == 0 else 7)}" if i < 3 else f"M{a} {y} H{b}", GRD, w, "big" if i == 3 else None))
        if i < 3:
            B.append(f'<path d="M{b+12} {y-w/2-5} L{b} {y} L{b+12} {y+w/2+5}Z" fill="{GRD}"/>')
    B.append(path(f"M{xl} {y0+RY+17} V{y+4.5}", GRD, 9))
    B += legend(185, 212, [("layer", "learnable weights", 178), ("grad", "gradient", 100)])
    svg("rnn_gradient_flow.svg", xl+24, 232, "Gradient flowing back through a simple RNN",
        "Three time steps of a simple RNN. The gradient starts at the loss and flows back in time. It passes through the weights and the tanh activation at every step and its arrow becomes thinner each time.", B)

# ---------------------------------------------------------------- 2. gradient, LSTM
def fig_lstm():
    x0, y0, gap = 74, 14, 44; B = []
    for k, s in enumerate(STEPS):
        x = x0 + k*(LW+gap); last = k == 2
        B.append(move(x, y0, [body(0, 0, LW, LH)] + lstm(names=False, tin=gap if k else 26, tout=0 if not last else 34) + [sym(26, LH+50, "x", s, INP, 21)]))
        if not last:
            B += [sym(x+LW+gap/2+2, y0+YS-12, "s", s, CEL, 18), sym(x+LW+gap/2+2, y0+YH+24, "h", s, HID, 18)]
    B += [sym(x0-30, y0+YS+6, "s", "T−3", CEL, 20, "end"), sym(x0-30, y0+YH+6, "h", "T−3", HID, 20, "end")]
    xe = x0+3*LW+2*gap
    B += [sym(xe+40, y0+YS+6, "s", "T", CEL, 20, "start"), sym(xe+18, y0+YH+26, "h", "T", HID, 18), loss(xe+52, y0+YH)]
    xo = x0+2*(LW+gap)+XO
    B.append(path(f"M{xe+36} {y0+YH-8} H{xo+8} V{y0+YS+8} H{x0-24}", GRD, 5, "big"))
    for k in range(3):
        x = x0+k*(LW+gap)
        B.append(move(x, y0, [op(XF, YS, "×"), op(XC, YS, "+")] + ([op(XO, 72, "tanh"), op(XO, 112, "×")] if k == 2 else [])))
    B += legend(150, 318, [("layer", "learnable weights", 200), ("op", "elementwise operation, no weights", 325), ("grad", "gradient", 100)], 17)
    svg("lstm_gradient_flow.svg", xe+80, 338, "Gradient flowing back along the cell state of an LSTM",
        "Three time steps of an LSTM. The gradient starts at the loss, reaches the cell state in the last step and flows back in time along the cell state. It crosses only elementwise operations and no learnable weights.", B)

# ---------------------------------------------------------------- 3. the four steps
def fig_steps():
    B = []; pw, ph = 392, 336
    P = [("1", "Forget gate", {"f"}), ("2", "Input gate and candidate", {"i"}), ("3", "Cell state update", {"s"}), ("4", "Output gate", {"q"})]
    for k, (n, t, on) in enumerate(P):
        x, y = (k % 2)*pw, (k//2)*ph
        B += [f'<circle cx="{x+80}" cy="{y+19}" r="12" fill="{INK}"/>', text(x+80, y+24, n, 14, "white", bold=True), text(x+100, y+25, t, 17, INK, "start", True)]
        B.append(move(x+72, y+44, [body(0, 0, LW, LH)] + lstm(on) + io(on)))
    B += legend(176, 2*ph+12, [("layer", "learnable weights", 190), ("op", "elementwise operation, no weights", 250)])
    svg("lstm_cell_steps.svg", 2*pw, 2*ph+34, "The four steps in an LSTM cell",
        "The same LSTM cell is drawn four times, each with one active part. Step 1, the forget gate is computed. Step 2, the input gate and the candidate are computed. Step 3, the old cell state is multiplied by the forget gate and the candidate, multiplied by the input gate, is added. Step 4, the output gate multiplies the tanh of the cell state to give the hidden state.", B)

# ---------------------------------------------------------------- 4. one layer vs four
def badge(x, y, n): return f'<circle cx="{x}" cy="{y}" r="10" fill="{WGT}"/>' + text(x, y+4.8, n, 13.5, "white", bold=True)
def fig_layers():
    B = []; y0 = 44
    xr, yr = 72, y0+LH-RH
    B += [text(xr+RW/2, 24, "Simple RNN: 1 set of weights", 17, bold=True)]
    B.append(move(xr, yr, [body(0, 0, RW, RH)] + rnn() + [sym(-34, RY+6, "h", "t−1", HID, anchor="end"), sym(RW+39, RY+6, "h", "t", HID, anchor="start"), sym(26, RH+48, "x", "t", INP), badge(RW/2, RY+28, "1")]))
    xl = 398
    B += [text(xl+LW/2, 24, "LSTM: 4 sets of weights", 17, bold=True)]
    B.append(move(xl, y0, [body(0, 0, LW, LH)] + lstm() + io() + [badge(x, YH+15, n) for x, n in zip((XF, XI, XC, XQ), "1234")]))
    B += legend(166, 340, [("layer", "learnable weights", 190), ("op", "elementwise operation, no weights", 250)])
    svg("rnn_vs_lstm_weights.svg", 740, 362, "Sets of learnable weights in a simple RNN and an LSTM",
        "The simple RNN has one set of learnable weights. The LSTM has four: one each for the forget gate, the input gate, the candidate and the output gate.", B)

# ---------------------------------------------------------------- 5. LSTM vs GRU
GW, GX = 262, dict(a=20, b=50, x=76, r=104, z=156, c=226)
def gru():
    g = GX; yh, yr, yx = 186, 204, 217
    hop = lambda x, y: f"V{y+6} a6 6 0 0 0 0 -12"
    return [path(f"M-30 {YS} H{GW+34}", HID, 2.4, "hid"), dot(g["a"], YS, HID), dot(g["b"], YS, HID),
        path(f"M{g['a']} {YS} V{yh} H{g['z']} V{YL+13}", HID, 1.8, "hid"), path(f"M{g['r']} {yh} V{YL+13}", HID, 1.8, "hid"),
        path(f"M{g['b']} {YS} V81", HID, 1.8, "hid"),
        path(f"M{g['b']} 103 V{yh-6} a6 6 0 0 1 0 12 V{yr} H{g['c']-9} V{YL+13}", HID, 1.8, "hid"),
        path(f"M{g['x']} {LH+30} V{yr+6} a6 6 0 0 0 0 -12 V{yh}", INP, 1.8), dot(g["x"], yh, INP), dot(g["x"], yx, INP),
        path(f"M{g['x']} {yx} H{g['c']+9} V{YL+13}", INP, 1.8, "inp"),
        path(f"M{g['r']} {YL-13} V92 H{g['b']+11}", INK, 1.8, "ink"),
        path(f"M{g['z']} {YL-13} V86", INK, 1.8, "ink"), path(f"M{g['z']} 64 V{YS+11}", INK, 1.8, "ink"),
        path(f"M{g['z']} 104 H{g['c']-11}", INK, 1.8, "ink"), dot(g["z"], 104, INK),
        path(f"M{g['c']} {YL-13} V115", INK, 1.8, "ink"), path(f"M{g['c']} 93 V{YS+11}", INK, 1.8, "ink"),
        layer(g["r"], YL, "σ"), layer(g["z"], YL, "σ"), layer(g["c"], YL, "tanh", 42),
        op(g["b"], 92, "×"), op(g["z"], YS, "×"), op(g["z"], 75, "1−", 11), op(g["c"], 104, "×"), op(g["c"], YS, "+"),
        sym(g["r"]-4, 122, "r", anchor="end"), sym(g["z"]-4, 122, "z", anchor="end")]
def fig_gru():
    B = []; y0 = 44; xl, xg = 72, 466
    B += [text(xl+LW/2, 24, "LSTM", 17, bold=True), text(xg+GW/2, 24, "GRU", 17, bold=True)]
    B.append(move(xl, y0, [body(0, 0, LW, LH)] + lstm() + io()))
    B.append(move(xg, y0, [body(0, 0, GW, LH)] + gru() + [sym(-34, YS+6, "h", "t−1", HID, anchor="end"), sym(GW+39, YS+6, "h", "t", HID, anchor="start"), sym(GX["x"], LH+48, "x", "t", INP)]))
    B += legend(181, 340, [("layer", "learnable weights", 190), ("op", "elementwise operation, no weights", 250)])
    svg("lstm_vs_gru_cells.svg", 806, 362, "LSTM and GRU cells",
        "The LSTM cell has a cell state and a hidden state, three gates and a candidate. The GRU cell has only a hidden state, a reset gate, an update gate and a candidate. The update gate multiplies the candidate, and one minus the update gate multiplies the previous hidden state.", B)

# ---------------------------------------------------------------- 6. highway and other paths, T = 3
ALT = "#1F6FB5"
def fade(o, parts): return f'<g opacity="{o}">' + "".join(parts) + "</g>"
def solid(x, y, w, h, rx): return f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" rx="{rx}" fill="white"/>'
def tip(x, y, d, c, r=6):
    """Arrowhead whose point is at (x, y), pointing left, up or down."""
    pts = {"l": f"M{x} {y} l{1.7*r:.1f} {-r} v{2*r}Z", "u": f"M{x} {y} l{-r} {1.7*r:.1f} h{2*r}Z", "d": f"M{x} {y} l{-r} {-1.7*r:.1f} h{2*r}Z"}[d]
    return f'<path d="{pts}" fill="{c}"/>'

def fig_paths():
    x0, y0, gap, w = 74, 22, 44, 2.6; B = []; X = [x0+k*(LW+gap) for k in range(3)]
    ln = lambda d: path(d, ALT, w)
    # faded background: the three cells
    for k in range(3):
        B.append(move(X[k], y0, [body(0, 0, LW, LH), fade(.22, [re.sub(r' marker-end="[^"]*"', "", q) for q in lstm(names=False, tin=gap if k else 26, tout=0 if k < 2 else 34)]),
                                 fade(.45, [sym(26, LH+50, "x", str(k+1), INP, 21)])]))
    # other paths, drawn backwards in time
    for k in (1, 2):
        gates, xp = (XF, XI, XC, XQ), XO-LW-gap
        P = [ln(f"M{XF} {YS} V{YL-22}"), ln(f"M{XC} {YS} V{YL-22}"), ln(f"M{XC} 92 H{XI} V{YL-22}"), ln(f"M{XO} 112 H{XQ} V{YL-22}")]
        P += [tip(x, YL-13, "d", ALT) for x in gates] + [ln(f"M{x} {YL+12} V{YH}") for x in gates]
        P += [ln(f"M{XQ} {YH} H{xp} V{YS+(20 if k == 1 else 12)}"), tip(-gap/2-6, YH, "l", ALT, 7), tip(xp, YS+(12 if k == 1 else 4), "u", ALT)]
        B.append(move(X[k], y0, P))
    # the highway
    xe, xo, xs = X[2]+LW, X[2]+XO, X[0]+XO
    B += [path(f"M{xe+36} {y0+YH} H{xo} V{y0+YS} H{xs+28}", GRD, 7), tip(xs+13, y0+YS, "l", GRD, 11)]
    # components on top of the paths, softened but readable
    for k in range(3):
        box = lambda x, s, ww=34: solid(x, YL, ww, 25, 3) + fade(.7 if k else .25, [layer(x, YL, s, ww)])
        rnd = lambda x, y, s: (solid(x, y, 40, 22, 11) if s == "tanh" else solid(x, y, 21, 21, 10.5)) + fade(.6 if k or x == XO else .25, [op(x, y, s)])
        B.append(move(X[k], y0, [box(XF, "σ"), box(XI, "σ"), box(XC, "tanh", 42), box(XQ, "σ"),
                                 rnd(XF, YS, "×"), rnd(XC, YS, "+"), rnd(XC, 92, "×"), rnd(XO, 72, "tanh"), rnd(XO, 112, "×")]))
    # states and loss
    B += [f'<circle cx="{xs}" cy="{y0+YS}" r="10" fill="white" stroke="{CEL}" stroke-width="3"/>', dot(xs, y0+YS, CEL), sym(xs, y0+YS-17, "s", "1", CEL, 21)]
    B += [sym(X[2]-gap/2+2, y0+YS-14, "s", "2", CEL, 18), sym(xe+40, y0+YS+6, "s", "3", CEL, 20, "start")]
    B += [sym(X[k]-gap/2+2, y0+YH+28, "h", str(k), HID, 18) for k in (1, 2)] + [sym(xe+18, y0+YH+28, "h", "3", HID, 18), loss(xe+52, y0+YH)]
    y = 328
    B += [path(f"M206 {y} H178", GRD, 7), tip(164, y, "l", GRD, 11), text(216, y+5, "highway", 17, INK, "start"),
          path(f"M372 {y} H342", ALT, w), tip(332, y, "l", ALT, 7), text(382, y+5, "other paths", 17, INK, "start")]
    B += legend(530, y, [("layer", "learnable weights", 200)], 17)
    svg("lstm_gradient_paths.svg", xe+80, 348, "The highway and the other paths of the gradient in an LSTM",
        "Three time steps of an LSTM, softened in the background. A thick red arrow starts at the loss, goes up to the cell state in the last step and runs straight back along the cell state to the cell state of step 1. Thinner blue lines leave this highway, go through the gates and the candidate to the previous hidden state, and join the cell state again one step earlier.", B)

for f in (fig_rnn, fig_lstm, fig_steps, fig_layers, fig_gru, fig_paths): f()
