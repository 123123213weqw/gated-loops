#!/usr/bin/env python3
"""Read-only status page for the loopgate experiments.

Serves one HTML page that reads the jsonl logs live on every request. No
dependencies beyond the standard library. Auto-refreshes itself.

    python3 serve_status.py --runs /data/wangyue/runs --port 8765
"""

import argparse
import glob
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REFRESH = 20
ROOT = "/data/wangyue/runs"
QUEUE = None   # newest queue under --runs; see queue_state()

STYLE = """
body{font:13px/1.45 ui-monospace,Menlo,Consolas,monospace;margin:16px;color:#222}
h2{font-size:14px;margin:18px 0 6px}
table{border-collapse:collapse;margin-bottom:8px}
th,td{padding:2px 9px;text-align:right;border-bottom:1px solid #eee;white-space:nowrap}
th{font-weight:600;text-align:right;color:#555}
td:first-child,th:first-child{text-align:left}
.run{max-width:980px}
.meta{color:#777}
.ok{color:#2a7}
.bad{color:#c33}
.warn{color:#b70}
.mono{font-family:inherit}
nav{margin:0 0 8px;font-size:13px}
nav a{color:#06c;margin-right:4px}
h2[id]{scroll-margin-top:8px}
figure{display:block;margin:8px 0 16px;max-width:100%}
figcaption{display:block}
figure .meta{display:block;margin:0 0 4px}
figure{margin:10px 0 18px}
figcaption{font-size:12px;color:#444;margin:2px 0 4px}
svg{background:#fff;border:1px solid #e5e5e5}
.grid{stroke:#eee;stroke-width:1}
.axis{stroke:#999;stroke-width:1}
.lbl{font-size:10px;fill:#555}
.lg{font-size:10px;fill:#333}
"""

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
           "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def svg_line(series, xlabel="", ylabel="", ylim=(0, 1), title="", width=440,
             height=190, xlog=False, notes=None):
    """series: list of (label, [(x, y), ...]). Inline SVG, no dependencies."""
    if not series:
        return '<p class=meta>no data</p>'
    lw = 14 + 6.2 * max(len(l) for l, _ in series)   # legend column width
    ml, mr, mt, mb = 44, 10, 10, 34
    mr += lw
    pw, ph = width - ml - mr, height - mt - mb
    xs = [x for _, pts in series for x, _ in pts if x is not None]
    ys = [y for _, pts in series for y, _ in pts if y is not None]
    if not xs:
        return "<p class=meta>no data</p>"
    y0, y1 = ylim
    if xlog:
        lo, hi = math.log2(max(min(xs), 1)), math.log2(max(max(xs), 2))
    else:
        lo, hi = 0, max(xs) * 1.04
    span_x = (hi - lo) or 1

    def X(x):
        v = math.log2(max(x, 1)) if xlog else x
        return ml + (v - lo) / span_x * pw

    def Y(y):
        return mt + (1 - (y - y0) / ((y1 - y0) or 1)) * ph

    out = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    if xlog:
        ticks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
        ticks = [t for t in ticks if min(xs) <= t <= max(xs)]
    else:
        step = max(xs) / 6 or 1
        mag = 10 ** max(0, len(str(int(step))) - 2)
        step = max(1, round(step / mag) * mag)
        ticks = list(range(0, int(max(xs)) + 1, int(step)))
    for t in ticks:
        out.append(f'<line class="grid" x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt+ph}"/>')
        out.append(f'<text class="lbl" x="{X(t):.1f}" y="{mt+ph+14}" text-anchor="middle">{t}</text>')
    nt = 5
    tick = (y1 - y0) / nt
    dec = max(0, min(4, -int(math.floor(math.log10(tick))) + 1)) if tick > 0 else 0
    for i in range(nt + 1):
        v = y0 + (y1 - y0) * i / nt
        out.append(f'<line class="grid" x1="{ml}" y1="{Y(v):.1f}" x2="{ml+pw}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="lbl" x="{ml-6}" y="{Y(v)+3:.1f}" text-anchor="end">{v:.{dec}f}</text>')
    out.append(f'<line class="axis" x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}"/>')
    out.append(f'<line class="axis" x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}"/>')
    for notes_x in notes or []:
        if min(xs) <= notes_x <= max(xs):
            out.append(f'<line x1="{X(notes_x):.1f}" y1="{mt}" x2="{X(notes_x):.1f}" y2="{mt+ph}" stroke="#bbb" stroke-dasharray="3 3"/>')
    for k, (label, pts) in enumerate(series):
        pts = [(x, y) for x, y in pts if x is not None and y is not None]
        if not pts:
            continue
        c = PALETTE[k % len(PALETTE)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.6"/>')
        for x, y in pts:
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.2" fill="{c}"/>')
        lx, ly = ml + pw + 8, mt + 10 + k * 13
        out.append(f'<rect x="{lx}" y="{ly-6}" width="12" height="3" fill="{c}"/>')
        out.append(f'<text class="lg" x="{lx+17}" y="{ly-1}">{label}</text>')
    out.append(f'<text class="lbl" x="{ml+pw/2:.0f}" y="{height-6}" text-anchor="middle">{xlabel}</text>')
    out.append(f'<text class="lbl" transform="translate(11,{mt+ph/2:.0f}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    out.append("</svg>")
    return "".join(out)


def fig(title, svg, note=""):
    n = f'<div class="meta">{note}</div>' if note else ""
    return f"<figure><figcaption>{title}</figcaption>{n}{svg}</figure>"


def fmt(v, nd=3):
    if v is None:
        return '<span class="meta">–</span>'
    return f"{v:.{nd}f}"


def run_dir(tag):
    """which experiment directory a tag lives in"""
    hits = glob.glob(os.path.join(ROOT, "*", f"{tag}.jsonl"))
    return os.path.basename(os.path.dirname(hits[0])) if hits else None


def all_runs():
    """(dir, tag, path) for every log under ROOT, newest directory first"""
    out = []
    for path in glob.glob(os.path.join(ROOT, "*", "*.jsonl")):
        tag = os.path.basename(path)[:-6]
        if tag.startswith(("smoke", "tmp", "cachebuild", "buildcache")):
            continue
        out.append((os.path.basename(os.path.dirname(path)), tag, path))
    return sorted(out)


def recs_of(tag):
    d = run_dir(tag)
    return read_jsonl(os.path.join(ROOT, d, f"{tag}.jsonl")) if d else []


def read_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "acc" in r or "val" in r:
                    rows.append(r)
    except OSError:
        pass
    return rows


def read_cfg(path):
    try:
        with open(path) as f:
            return json.loads(f.readline()).get("config", {})
    except Exception:
        return {}


def running_tags():
    """tags that are alive: local processes, or a relayed queue from another host"""
    tags = set()
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="ignore")
            except OSError:
                continue
            if "loopgate.py" in cmd or "retrofit" in cmd:
                parts = cmd.split()
                if "--tag" in parts:
                    tags.add(parts[parts.index("--tag") + 1])
    except OSError:
        pass
    # Runs on another host are relayed here. Their queue has no ALL DONE and
    # their jsonl keeps being rewritten, so a recent mtime means alive.
    now = time.time()
    for queue in glob.glob(os.path.join(ROOT, "*", "queue*.status")):
        try:
            if "ALL DONE" in open(queue).read():
                continue
        except OSError:
            continue
        for path in glob.glob(os.path.join(os.path.dirname(queue), "*.jsonl")):
            try:
                if now - os.path.getmtime(path) < 900:
                    tags.add(os.path.basename(path)[:-6])
            except OSError:
                continue
    return tags


def queue_state():
    """(last line, is finished) from the newest queue file under ROOT"""
    path = QUEUE
    if path is None:
        cands = [p for p in glob.glob(os.path.join(ROOT, "*", "queue*.status"))
                 if os.path.getmtime(p) > time.time() - 6 * 3600]
        if not cands:
            return None, None
        path = max(cands, key=os.path.getmtime)
    try:
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError:
        return None, None
    if not lines:
        return None, None
    return lines[-1], lines[-1].startswith("ALL DONE")


def table_synth(recs, cfg, tag):
    if not recs:
        return ""
    last = recs[-1]
    Ls = sorted(last["acc"], key=int)
    best = {}
    for L in Ls:
        a = last["acc"][L]
        for k in ("ptr1", "ptr2", "ptr3", "ptr4", "ptr8"):
            best[k] = max(best.get(k, 0), a.get(k, 0))
    rows = []
    for L in Ls:
        a = last["acc"][L]
        cls = ' class="ok"' if a.get("ptr3", 0) >= 0.99 else ""
        rows.append(
            f"<tr><td>L={L}</td><td>{fmt(a.get('copy'))}</td>"
            f"<td>{fmt(a.get('ptr1'))}</td><td>{fmt(a.get('ptr2'))}</td>"
            f"<td{cls}>{fmt(a.get('ptr3'))}</td><td>{fmt(a.get('ptr4'))}</td>"
            f"<td>{fmt(a.get('ptr8'))}</td></tr>")
    return (
        f'<h2 class="run">{tag} <span class="meta">step {last["step"]} / '
        f'{cfg.get("steps", "?")} · {last.get("min", "?")} min · '
        f'loss {fmt(last.get("loss"), 4)}</span></h2>'
        f'<table><tr><th>loops</th><th>copy</th><th>ptr1</th><th>ptr2</th>'
        f'<th>ptr3</th><th>ptr4</th><th>ptr8</th></tr>{"".join(rows)}</table>'
    )


def table_retro(recs, cfg, tag):
    if not recs:
        return ""
    rows = []
    for r in recs:
        v = r["val"]
        g = r.get("gate", {})
        gtxt = ""
        if g:
            vals = list(g.values())
            if all(isinstance(x, (int, float)) for x in vals):
                gtxt = f"{min(vals):.3f}–{max(vals):.3f}"
        rows.append(
            f'<tr><td>{r["step"]}</td><td>{fmt(r["loss"], 4)}</td>'
            + "".join(f"<td>{fmt(v[k], 4)}</td>" for k in sorted(v))
            + f'<td>{gtxt}</td></tr>')
    head = "".join(f"<th>{k}</th>" for k in sorted(recs[-1]["val"]))
    return (
        f'<h2 class="run">{tag} <span class="meta">'
        f'{cfg.get("variant", "")} · {len(recs)} evals · '
        f'{recs[-1].get("min", "?")} min</span></h2>'
        f'<table><tr><th>step</th><th>train</th>{head}<th>gate</th></tr>'
        f'{"".join(rows)}</table>'
    )


def gmean(g, key):
    d = g.get(key, {})
    v = [x for k, x in d.items() if k.startswith("t")]
    return sum(v) / len(v) if v else None


def table_gates(recs, tag):
    rows = []
    for r in recs:
        if "gates" not in r:
            continue
        g = r["gates"]
        rows.append(
            f"<tr><td>{r['step']}</td>"
            f"<td>{fmt(gmean(g, 'copy@L4'))}</td>"
            f"<td>{fmt(gmean(g, 'ptr1@L4'))}</td>"
            f"<td>{fmt(gmean(g, 'ptr2@L4'))}</td>"
            f"<td>{fmt(gmean(g, 'ptr3@L4'))}</td></tr>")
    if not rows:
        return ""
    return (
        f'<table><tr><th>step</th><th>copy</th><th>ptr1</th><th>ptr2</th>'
        f'<th>ptr3</th></tr>{"".join(rows)}</table>'
    )



# ------------------------------------------------------------------ charts
# All charts are drawn from the jsonl logs on every request, so a run that is
# still training shows up with whatever evals it has written so far.

def acc_series(tags, key, L):
    """accuracy of `key` at loop count L over training steps, one line per run"""
    out = []
    for tag in tags:
        recs = read_jsonl(os.path.join(ROOT, "loopgate", f"{tag}.jsonl"))
        pts = [(r["step"], r["acc"].get(L, {}).get(key)) for r in recs]
        if pts:
            out.append((tag, pts))
    return out


def chart_hop_vs_step(tags, key="ptr3", L="4", title="", notes=()):
    return fig(title, svg_line(acc_series(tags, key, L), "step", "accuracy",
                               (0, 1), width=640, height=200, notes=list(notes)))


def chart_final_vs_loops(tag, keys=("ptr1", "ptr2", "ptr3", "ptr4")):
    """accuracy of the latest eval as a function of loop count, one line per hop"""
    recs = read_jsonl(os.path.join(ROOT, "loopgate", f"{tag}.jsonl"))
    if not recs:
        return ""
    acc = recs[-1]["acc"]
    Ls = sorted(acc, key=int)
    series = [(k, [(int(L), acc[L].get(k)) for L in Ls]) for k in keys]
    return fig(f"{tag} · accuracy vs loop count (step {recs[-1]['step']})",
               svg_line(series, "loops at test time", "accuracy", (0, 1),
                        width=440, height=190, xlog=True))


def chart_gate(tag, step_keys=("t2", "t3", "t4")):
    """mean executed fraction / angle per loop index, by task"""
    recs = [r for r in read_jsonl(os.path.join(ROOT, "loopgate", f"{tag}.jsonl"))
            if "gates" in r]
    if not recs:
        return ""
    series = []
    for sk in step_keys:
        pts = [(r["step"], gmean(r["gates"], f"ptr2@L4"), ) for r in recs]
        vals = []
        for r in recs:
            d = r["gates"].get("ptr2@L4", {})
            v = d.get(f"{sk}l-1", d.get(f"{sk}l0"))
            vals.append(v)
        series.append((f"ptr2 · loop {sk[1]}", list(zip([r["step"] for r in recs], vals))))
    return fig(f"{tag} · gate value on 2-hop inputs (L=4)",
               svg_line(series, "step", "gate value", (0, 1), width=440, height=190),
               note="rotation-gate runs report angle/pi or executed fraction; scale gates report g")


def chart_scale_compare(tags, key, L, title, ylabel="accuracy", notes=()):
    return fig(title, svg_line(acc_series(tags, key, L), "step", ylabel, (0, 1),
                               width=640, height=200, notes=list(notes)))


def chart_retrofit(group, runs, title):
    """validation loss curves for the pretrained-LM experiments"""
    series = []
    for tag, label, key in runs:
        recs = read_jsonl(os.path.join(ROOT, group, f"{tag}.jsonl"))
        pts = [(r["step"], r["val"].get(key)) for r in recs]
        if pts:
            series.append((label, pts))
    ys = [y for _, p in series for _, y in p]
    if not ys:
        return ""
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.15 or 0.01
    return fig(title, svg_line(series, "step", "validation loss", (lo - pad, hi + pad),
                               width=440, height=190))


def charts_html(live):
    """the fixed set of charts, drawn from whichever runs exist"""
    out = []
    # 1. does the loop actually run: required depth vs loop count, every scale
    series = []
    for t, label in (("s256", "3.2M"), ("s384", "7.2M"), ("s512", "12.7M")):
        recs = read_jsonl(os.path.join(ROOT, "loopgate", f"{t}.jsonl"))
        if recs:
            acc = recs[-1]["acc"]
            series.append((label, [(int(L), acc[L].get("ptr3")) for L in sorted(acc, key=int)]))
    out.append(fig(
        "3-hop needs exactly L=3 at every model size",
        svg_line(series, "loops at test time", "3-hop accuracy", (0, 1),
                 width=440, height=190, xlog=True),
        "lines that coincide mean the result does not depend on parameter count"))
    # 2. the phase change: 3-hop over training steps
    out.append(fig(
        "3-hop is a phase change, and it lands later than 6k steps",
        svg_line(acc_series(["r3_fixed", "s256", "s384", "s512", "d_skip_p00"], "ptr3", "4"),
                 "step", "3-hop accuracy", (0, 1), width=640, height=200),
        "6000-step runs stop before the transition; 12000-step runs all reach 1.0"))
    # 3. extra loops do not add hops
    recs = read_jsonl(os.path.join(ROOT, "loopgate", "r10_fixed.jsonl"))
    if recs:
        acc = recs[-1]["acc"]
        Ls = sorted(acc, key=int)
        out.append(fig(
            "Extra loops never teach a new hop",
            svg_line([(k, [(int(L), acc[L].get(k)) for L in Ls])
                      for k in ("ptr1", "ptr2", "ptr3", "ptr4")],
                     "loops at test time", "accuracy", (0, 1), width=440, height=190, xlog=True),
            "r10_fixed: trained on <=2 hops, tested at up to 32 loops"))
    # 4. the price
    series = []
    for t, label in (("d_skip_p00", "no price"), ("d_skip_p01", "price 0.1"),
                     ("d_skip_p03", "price 0.3")):
        recs = read_jsonl(os.path.join(ROOT, "loopgate", f"{t}.jsonl"))
        pts = [(r["step"], gmean(r.get("gates", {}), "ptr2@L4")) for r in recs]
        series.append((label, pts))
    out.append(fig(
        "Compute price: fraction of tokens running extra loops",
        svg_line(series, "step", "executed fraction", (0, 1), width=440, height=190),
        "d_skip_*: 4 loops always available; priced runs close by step 2000"))
    out.append(fig(
        "Same runs, 3-hop accuracy",
        svg_line(acc_series(["d_skip_p00", "d_skip_p01", "d_skip_p03"], "ptr3", "4"),
                 "step", "3-hop accuracy", (0, 1), width=440, height=190),
        "unpriced run reaches 1.0 at 8000; priced runs stay <=0.18"))
    # 4b. clean-corpus retrofit (TinyStories), compute-matched
    out.append(chart_retrofit("retrofit3", [
        ("ts_control_4k", "no loop (4000 steps)", "n1"),
        ("ts_fixed_3k", "middle 10 layers x2 (3000 steps)", "n2"),
        ("ts_gate_3k", "loop + GLM-style gate (3000 steps)", "n2")],
        "SmolLM-135M on TinyStories, equal FLOPs (120k pass-steps)"))
    # 4c. 1.7B validation
    out.append(chart_retrofit("retrofit4", [
        ("b1_control_4k", "no loop (4000 steps, 24 passes)", "n1"),
        ("b1_fixed_3k", "middle 8:16 x2 (3000 steps, 32 passes)", "n2"),
        ("b1_gate_3k", "loop + gate (3000 steps, 32 passes)", "n2")],
        "SmolLM2-1.7B on TinyStories, equal FLOPs (96k pass-steps)"))

    # 5. retrofit
    out.append(chart_retrofit("retrofit2", [("r2_control", "no loop", "n1"),
                                             ("r2_fixed", "middle 10 layers x2", "n2"),
                                             ("r2_rot", "loop + rotation gate", "n2")],
                              "SmolLM-135M, middle block looped (+33% passes)"))
    out.append(chart_retrofit("retrofit", [("rt_control", "no loop", "1"),
                                            ("rt_fixed", "whole stack x2", "2"),
                                            ("rt_gate", "whole stack x2 + gate", "2")],
                              "SmolLM-135M, whole stack looped (+100% passes)"))
    return "".join(out)

def page():
    live = running_tags()
    qlast, qdone = queue_state()
    synth, retr, gates = [], [], []
    for sub, tag, path in all_runs():
        recs = read_jsonl(path)
        cfg = read_cfg(path)
        if not recs:
            synth.append((tag, f'<h2 class="run">{tag} <span class="meta">{sub}</span></h2>'
                               f'<p class="meta">started, no eval yet</p>'))
        elif "acc" in recs[-1]:
            synth.append((tag, table_synth(recs, cfg, tag)))
            gates.append(table_gates(recs, tag))
        else:
            retr.append(table_retro(recs, cfg, tag))

    live_parts = []
    for tag in sorted(live):
        recs = recs_of(tag)
        if not recs:
            continue
        if "acc" in recs[-1]:                      # synthetic task
            live_parts.append(fig(
                f"{tag} · training so far",
                svg_line([(k, [(r["step"], r["acc"].get("4", {}).get(k)) for r in recs])
                          for k in ("ptr2", "ptr3", "ptr4")],
                         "step", "accuracy at L=4", (0, 1), width=640, height=200)))
            live_parts.append(chart_final_vs_loops(tag))
        else:                                       # pretrained-LM retrofit
            live_parts.append(fig(
                f"{tag} · validation loss",
                svg_line([(k, [(r["step"], r["val"].get(k)) for r in recs])
                          for k in sorted(recs[-1]["val"])],
                         "step", "validation loss",
                         (min(v for r in recs for v in r["val"].values()) * 0.98,
                          max(v for r in recs for v in r["val"].values()) * 1.02),
                         width=640, height=200)))
    live_charts = "".join(live_parts)
    head = (
        "<nav>"
        "<a href='#running'>Running</a> · <a href='#charts'>Charts</a> · "
        "<a href='#tables'>All runs</a> · <a href='#retrofit'>Retrofit</a>"
        "</nav>"
        f"<p class=meta>Updated {time.strftime('%H:%M:%S')} · auto-refresh {REFRESH}s · "
        + (" · ".join(f"<b>{t}</b>" for t in sorted(live)) if live else "nothing running")
        + (f" · queue: {qlast}" if qlast and not qdone else "")
        + "</p>"
    )
    return (
        "<!doctype html><meta charset=utf-8>"
        f"<meta http-equiv=refresh content={REFRESH}>"
        f"<title>loopgate status</title><style>{STYLE}</style>"
        f"{head}"
        f"<h2 id=running>Running</h2>{live_charts or '<p class=meta>nothing running</p>'}"
        f"<h2 id=running2>Running · numbers</h2>{''.join(h for tag, h in synth if tag in live) or '<p class=meta>none</p>'}"
        "<h2 id=charts>Charts</h2>"
        + charts_html(live)
        + f"<h2 id=tables>All runs · accuracy vs loops</h2>{''.join(h for _, h in synth)}"
        f"<h2>Gate value by task</h2>{''.join(gates)}"
        f"<h2 id=retrofit>Pretrained retrofit</h2>{''.join(retr) or '<p class=meta>none</p>'}"
    )


_CACHE = {"at": 0.0, "body": b""}
_LOCK = threading.Lock()


def cached_page():
    """Rendering reads every log under ROOT; when the host is loaded that can
    take longer than a browser is willing to wait, so render at most once per
    REFRESH and serve the last finished page in between."""
    with _LOCK:
        if time.time() - _CACHE["at"] >= REFRESH:
            _CACHE["body"] = page().encode()
            _CACHE["at"] = time.time()
    return _CACHE["body"]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        try:
            body = cached_page()
        except Exception as e:                       # a half-written jsonl line
            body = f"<p>render failed: {e}</p>".encode()
        if not body:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=ROOT)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--queue", default=QUEUE)
    args = ap.parse_args()
    ROOT, QUEUE = args.runs, args.queue
    print(f"serving {ROOT} on 0.0.0.0:{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
