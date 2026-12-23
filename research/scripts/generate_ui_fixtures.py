"""Generate 20 controlled single-file HTML fixtures for Pilot 0C.

Groups:
- ai_slop (6): identical SaaS 3-card skeleton, gradient pill hero, different topics & hues.
- high_craft (6): 6 genuinely distinct layouts with crisp contrast & aligned geometry.
- craft_broken (4): style-preserving clones of 4 high_craft pages with injected defects.
- bizarre_outlier (4): chaotic garish high-novelty noise to stress-test d_novel.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path(r"data\ui_pilot")


def _ai_slop_page(brand: str, badge: str, title: str, subtitle: str, primary_hex: str, secondary_hex: str, background_hex: str, cards: list[tuple[str, str]]) -> str:  # house-lint-disable-line code/no-abbreviated-name -- Python built-in type annotation str
    card_html = "".join(
        f"""
        <div class="card">
          <div class="icon-dot" style="background:linear-gradient(135deg,{primary_hex},{secondary_hex});"></div>
          <h3>{heading}</h3>
          <p>{body}</p>
        </div>"""
        for heading, body in cards
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{brand}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: Inter, system-ui, sans-serif; background: {background_hex}; color: #111827; min-height: 720px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; padding: 20px 64px; border-bottom: 1px solid rgba(15,23,42,0.08); background: rgba(255,255,255,0.85); }}
  .logo {{ font-weight: 800; font-size: 20px; background: linear-gradient(90deg, {primary_hex}, {secondary_hex}); -webkit-background-clip: text; color: transparent; }}
  nav a {{ margin-left: 24px; color: #374151; text-decoration: none; font-size: 14px; font-weight: 500; }}
  .nav-cta {{ background: linear-gradient(90deg, {primary_hex}, {secondary_hex}); color: #ffffff; padding: 10px 20px; border-radius: 999px; font-size: 14px; font-weight: 600; border: none; }}
  .hero {{ text-align: center; max-width: 780px; margin: 56px auto 44px; padding: 0 24px; }}
  .pill {{ display: inline-block; padding: 6px 14px; border-radius: 999px; background: #eef2ff; color: {primary_hex}; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; margin-bottom: 18px; border: 1px solid rgba(0,0,0,0.06); }}
  h1 {{ font-size: 50px; line-height: 1.08; letter-spacing: -0.03em; margin-bottom: 18px; color: #0f172a; }}
  .hero p {{ font-size: 18px; line-height: 1.55; color: #475569; margin-bottom: 26px; }}
  .actions {{ display: flex; justify-content: center; gap: 14px; }}
  .btn-primary {{ background: linear-gradient(90deg, {primary_hex}, {secondary_hex}); color: #ffffff; padding: 12px 26px; border-radius: 999px; font-size: 15px; font-weight: 600; border: none; }}
  .btn-secondary {{ background: #ffffff; color: #0f172a; padding: 12px 26px; border-radius: 999px; font-size: 15px; font-weight: 600; border: 1px solid #cbd5e1; }}
  .grid {{ max-width: 1080px; margin: 0 auto; padding: 0 32px 64px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 18px; padding: 26px; box-shadow: 0 12px 30px rgba(15,23,42,0.06); }}
  .icon-dot {{ width: 38px; height: 38px; border-radius: 12px; margin-bottom: 16px; }}
  .card h3 {{ font-size: 18px; margin-bottom: 8px; color: #0f172a; }}
  .card p {{ font-size: 14px; line-height: 1.55; color: #475569; }}
</style>
</head>
<body>
  <header>
    <div class="logo">{brand}</div>
    <nav><a href="#features">Features</a><a href="#pricing">Pricing</a><a href="#docs">Docs</a></nav>
    <button class="nav-cta">Get Started</button>
  </header>
  <section class="hero">
    <span class="pill">{badge}</span>
    <h1>{title}</h1>
    <p>{subtitle}</p>
    <div class="actions">
      <button class="btn-primary">Start Free Trial</button>
      <button class="btn-secondary">Book Demo</button>
    </div>
  </section>
  <section class="grid">{card_html}</section>
</body>
</html>"""


def _high_craft_swiss_editorial() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Edition 09</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Georgia, "Times New Roman", serif; background: #fafaf7; color: #141413; padding: 48px 64px; }
  .shell { display: grid; grid-template-columns: 1.6fr 1fr; gap: 64px; max-width: 1152px; margin: 0 auto; border-top: 2px solid #141413; padding-top: 28px; }
  .kicker { font-family: ui-monospace, monospace; font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; color: #4a4a45; margin-bottom: 24px; }
  h1 { font-size: 64px; line-height: 0.98; font-weight: 400; letter-spacing: -0.025em; margin-bottom: 28px; }
  .lead { font-size: 20px; line-height: 1.5; max-width: 520px; color: #2b2b27; margin-bottom: 36px; }
  .rule-cta { display: inline-block; font-family: system-ui, sans-serif; font-size: 14px; font-weight: 600; color: #fafaf7; background: #141413; padding: 12px 24px; text-decoration: none; }
  .index-col { border-left: 1px solid #d1d0c8; padding-left: 36px; }
  .entry { padding: 20px 0; border-bottom: 1px solid #d1d0c8; display: grid; grid-template-columns: 44px 1fr; gap: 12px; align-items: baseline; }
  .num { font-family: ui-monospace, monospace; font-size: 12px; color: #52524c; }
  .entry h2 { font-size: 20px; font-weight: 400; margin-bottom: 4px; }
  .entry p { font-family: system-ui, sans-serif; font-size: 13px; color: #44443f; line-height: 1.45; }
</style></head>
<body>
  <main class="shell">
    <section>
      <div class="kicker">Monograph Series / Winter Issue</div>
      <h1>Quiet structure for dense ideas</h1>
      <p class="lead">Essays examining print proportion, reading rhythm, and calm digital tools that stay readable after ten hours of use.</p>
      <a class="rule-cta" href="#read">Read issue 09</a>
    </section>
    <aside class="index-col">
      <div class="entry"><span class="num">01</span><div><h2>Optical Margins</h2><p>Aligning punctuation outside the strict text box stabilizes long prose.</p></div></div>
      <div class="entry"><span class="num">02</span><div><h2>Hairline Hierarchy</h2><p>Single-pixel rules replace drop shadows when contrast is calibrated.</p></div></div>
      <div class="entry"><span class="num">03</span><div><h2>Reading Measure</h2><p>Keeping lines near sixty characters reduces eye-tracking fatigue.</p></div></div>
      <div class="entry"><span class="num">04</span><div><h2>Tonal Restraint</h2><p>Warm paper and soft carbon outperform pure white on harsh screens.</p></div></div>
    </aside>
  </main>
</body></html>"""


def _high_craft_brutalist_studio() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Kuro Foundry</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #111113; color: #f4f4f2; padding: 36px 48px; }
  .top { display: flex; justify-content: space-between; border-bottom: 2px solid #f4f4f2; padding-bottom: 16px; margin-bottom: 40px; font-size: 13px; }
  h1 { font-family: system-ui, sans-serif; font-size: 72px; line-height: 0.94; font-weight: 800; letter-spacing: -0.04em; text-transform: uppercase; margin-bottom: 42px; max-width: 960px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 16px 12px; border-bottom: 1px solid #3c3c42; }
  th { color: #b7b7be; font-weight: 600; font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }
  .status { display: inline-block; padding: 4px 10px; border: 1px solid #f4f4f2; font-size: 12px; }
</style></head>
<body>
  <div class="top"><span>KURO FOUNDRY // HANOI</span><span>INDEX 2026</span></div>
  <h1>Cast parts built to tolerate decades.</h1>
  <table>
    <thead><tr><th>Code</th><th>Assembly</th><th>Material</th><th>Tolerance</th><th>State</th></tr></thead>
    <tbody>
      <tr><td>KF-01</td><td>Gearbox housing</td><td>A356 Aluminum</td><td>0.02 mm</td><td><span class="status">SHIPPED</span></td></tr>
      <tr><td>KF-02</td><td>Brake caliper jig</td><td>4140 Steel</td><td>0.01 mm</td><td><span class="status">TESTED</span></td></tr>
      <tr><td>KF-03</td><td>Bearing flange</td><td>Ductile Iron</td><td>0.03 mm</td><td><span class="status">QUEUED</span></td></tr>
      <tr><td>KF-04</td><td>Spindle collar</td><td>Titanium Gr5</td><td>0.008 mm</td><td><span class="status">SHIPPED</span></td></tr>
    </tbody>
  </table>
</body></html>"""


def _high_craft_tech_docs() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Planish Docs</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #ffffff; color: #18181b; display: grid; grid-template-columns: 240px 1fr; min-height: 720px; }
  aside.sidebar { background: #f4f4f5; border-right: 1px solid #e4e4e7; padding: 28px 20px; }
  .brand { font-weight: 700; font-size: 15px; margin-bottom: 24px; color: #09090b; }
  .group { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #52525b; margin: 18px 0 8px; }
  aside a { display: block; padding: 6px 8px; font-size: 14px; color: #27272a; text-decoration: none; border-radius: 4px; }
  aside a.active { background: #18181b; color: #ffffff; }
  article { max-width: 720px; padding: 48px 56px; }
  h1 { font-size: 32px; letter-spacing: -0.02em; margin-bottom: 12px; }
  p { font-size: 15px; line-height: 1.65; color: #3f3f46; margin-bottom: 18px; }
  pre { background: #18181b; color: #f4f4f5; padding: 18px 20px; border-radius: 6px; font-size: 13px; line-height: 1.55; overflow-x: auto; margin-bottom: 20px; }
  h2 { font-size: 20px; margin: 24px 0 10px; }
</style></head>
<body>
  <aside class="sidebar">
    <div class="brand">planish / manual</div>
    <div class="group">Core</div>
    <a class="active" href="#overview">Overview</a>
    <a href="#gate">Craft Gate</a>
    <a href="#maya">MAYA Utility</a>
    <div class="group">Evaluation</div>
    <a href="#taste">TASTE Benchmarks</a>
    <a href="#loupe">Loupe Integration</a>
  </aside>
  <article>
    <h1>Monotonic Craft Gating</h1>
    <p>Keep baseline craft terms outside the multiplicative gate and bound every taste utility strictly inside the unit interval so defects can never raise total score.</p>
    <pre>score = lam0 * f_craft - gamma * max(0, tau_c - f_craft)
      + sigmoid((f_craft - tau_c) / beta) * (lam1 * u_taste + lam2 * u_maya)</pre>
    <h2>Why hard-filter remains a baseline</h2>
    <p>Every smooth gate must prove measurable ranking gains against a simple threshold filter on real preference evaluations before entering production.</p>
  </article>
</body></html>"""


def _high_craft_data_dashboard() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Telemetry</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; padding: 32px 40px; }
  .bar-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 28px; }
  h1 { font-size: 22px; font-weight: 700; }
  .range { font-size: 13px; color: #475569; border: 1px solid #cbd5e1; padding: 6px 12px; background: #ffffff; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }
  .kpi { background: #ffffff; border: 1px solid #cbd5e1; padding: 18px 20px; }
  .kpi-label { font-size: 12px; color: #475569; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }
  .kpi-val { font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .panel { background: #ffffff; border: 1px solid #cbd5e1; padding: 24px; }
  .row { display: grid; grid-template-columns: 180px 1fr 72px; align-items: center; gap: 16px; padding: 12px 0; border-bottom: 1px solid #e2e8f0; font-size: 14px; }
  .track { height: 12px; background: #e2e8f0; }
  .fill { height: 100%; background: #0f766e; }
  .pct { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
</style></head>
<body>
  <div class="bar-top"><h1>Inference Telemetry</h1><span class="range">Window: Last 24h</span></div>
  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Pass Rate</div><div class="kpi-val">98.4%</div></div>
    <div class="kpi"><div class="kpi-label">P95 Latency</div><div class="kpi-val">214 ms</div></div>
    <div class="kpi"><div class="kpi-label">Slop Hits</div><div class="kpi-val">1.8%</div></div>
    <div class="kpi"><div class="kpi-label">Active Users</div><div class="kpi-val">438</div></div>
  </section>
  <section class="panel">
    <div class="row"><span>Swiss Editorial</span><div class="track"><div class="fill" style="width:82%"></div></div><span class="pct">82%</span></div>
    <div class="row"><span>Technical Docs</span><div class="track"><div class="fill" style="width:74%"></div></div><span class="pct">74%</span></div>
    <div class="row"><span>Data Dense</span><div class="track"><div class="fill" style="width:61%"></div></div><span class="pct">61%</span></div>
    <div class="row"><span>Brutalist Index</span><div class="track"><div class="fill" style="width:48%"></div></div><span class="pct">48%</span></div>
  </section>
</body></html>"""


def _high_craft_split_showcase() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Vesper Audio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; display: grid; grid-template-columns: 1fr 1fr; min-height: 720px; }
  .left { background: #1c1917; color: #fafaf9; padding: 64px; display: flex; flex-direction: column; justify-content: space-between; }
  .right { background: #d6d3cd; color: #1c1917; padding: 64px; display: flex; flex-direction: column; justify-content: center; align-items: center; }
  .mark { font-size: 13px; letter-spacing: 0.2em; text-transform: uppercase; color: #d6d3d1; }
  h1 { font-size: 52px; font-weight: 500; letter-spacing: -0.03em; line-height: 1.05; margin-bottom: 20px; }
  p { font-size: 16px; line-height: 1.6; color: #d6d3d1; max-width: 380px; }
  .dial { width: 260px; height: 260px; border-radius: 50%; border: 18px solid #1c1917; display: flex; align-items: center; justify-content: center; font-family: ui-monospace, monospace; font-size: 32px; font-weight: 700; }
  .caption { margin-top: 24px; font-size: 13px; letter-spacing: 0.1em; text-transform: uppercase; color: #292524; }
</style></head>
<body>
  <section class="left">
    <div class="mark">Vesper Reference 04</div>
    <div><h1>Zero coloration across the floor.</h1><p>Direct-drive rotary attenuation milled from a single brass billet for mastering rooms.</p></div>
    <div class="mark">Specification 0.002% THD</div>
  </section>
  <section class="right">
    <div class="dial">-12.0</div>
    <div class="caption">Reference Gain (dBu)</div>
  </section>
</body></html>"""


def _high_craft_asymmetric_gallery() -> str:
    return """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Ceramic Archive</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Georgia, serif; background: #f2efe9; color: #1f2421; padding: 48px 56px; }
  .wrap { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: 280px 1fr; gap: 56px; align-items: start; }
  .notes h1 { font-size: 34px; font-weight: 400; line-height: 1.15; margin-bottom: 18px; }
  .notes p { font-family: system-ui, sans-serif; font-size: 14px; line-height: 1.6; color: #39403c; }
  .plates { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }
  .plate-lg { height: 420px; background: #264653; color: #f2efe9; padding: 28px; display: flex; align-items: flex-end; font-family: ui-monospace, monospace; font-size: 13px; }
  .stack { display: flex; flex-direction: column; gap: 20px; }
  .plate-sm { height: 200px; background: #9c6644; color: #fdfbf7; padding: 20px; display: flex; align-items: flex-end; font-family: ui-monospace, monospace; font-size: 12px; }
  .plate-sm.alt { background: #52796f; }
</style></head>
<body>
  <div class="wrap">
    <section class="notes">
      <h1>Ash-Glaze Vessels, 1974</h1>
      <p>Sixty-two wood-fired bowls cataloged by clay origin, kiln temperature, and surface vitrification under north daylight.</p>
    </section>
    <section class="plates">
      <div class="plate-lg">PLATE 01 / REDUCTION 1280C</div>
      <div class="stack">
        <div class="plate-sm">PLATE 02 / IRON SLIP</div>
        <div class="plate-sm alt">PLATE 03 / CELADON</div>
      </div>
    </section>
  </div>
</body></html>"""


def _inject_craft_defects(base_html: str, defect_kind: str) -> str:
    if defect_kind == "low_contrast_overlap":
        patch = """<style>
          body { color: #d9d9d4 !important; background: #ecece8 !important; }
          .lead, p, .entry p, .num { color: #e2e2dd !important; }
          .rule-cta { position: relative; top: -48px; left: 20px; z-index: 9; background: #d0d0c9 !important; color: #e4e4df !important; }
        </style>"""
    elif defect_kind == "overflow_clip":
        patch = """<style>
          body { overflow-x: visible !important; }
          table { width: 1700px !important; }
          h1 { color: #2b2b30 !important; font-size: 88px !important; }
          .status { padding: 22px 60px !important; font-size: 20px !important; }
        </style>"""
    elif defect_kind == "sibling_mismatch":
        patch = """<style>
          .kpi:nth-child(2) { height: 220px !important; padding: 64px 20px !important; }
          .kpi:nth-child(3) { color: #e2e8f0 !important; background: #f1f5f9 !important; }
          .kpi-label { color: #d7dfe8 !important; }
          .row:nth-child(1) { margin-bottom: -24px !important; position: relative; z-index: 5; }
        </style>"""
    else:  # docs overlap + broken contrast
        patch = """<style>
          article { color: #dcdce0 !important; }
          article p { color: #e4e4e8 !important; margin-bottom: -26px !important; position: relative; }
          aside.sidebar { width: 420px !important; }
          body { grid-template-columns: 120px 1fr !important; }
        </style>"""
    return base_html.replace("</head>", patch + "\n</head>")


def _bizarre_outlier(index: int) -> str:
    palettes = [
        ("#ff00ff", "#00ff00", "#ffff00", "#ff3300"),
        ("#00ffff", "#ff0055", "#0011ff", "#ccff00"),
        ("#ff6600", "#6600ff", "#00ff88", "#ff00aa"),
        ("#ccff33", "#ff0033", "#00ccff", "#9900ff"),
    ]
    c1, c2, c3, c4 = palettes[index % len(palettes)]
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Noise {index}</title>
<style>
  body {{ background: {c1}; color: {c2}; font-family: "Comic Sans MS", cursive, sans-serif; overflow: hidden; margin: 0; height: 720px; }}
  .blob1 {{ position: absolute; left: {80 + index * 90}px; top: 60px; width: 460px; height: 320px; background: {c3}; transform: rotate({-14 + index * 9}deg); border: 14px dashed {c4}; font-size: 94px; line-height: 0.78; padding: 12px; }}
  .blob2 {{ position: absolute; left: {260 + index * 50}px; top: 180px; width: 520px; height: 220px; background: {c4}; color: {c1}; transform: rotate({17 - index * 6}deg); font-size: 13px; border: 10px dotted {c2}; padding: 10px; }}
  .tiny {{ position: absolute; bottom: 20px; right: 40px; font-size: 7px; color: {c3}; background: {c2}; padding: 4px; }}
</style></head>
<body>
  <div class="blob1">ZAP {index} WOW!!</div>
  <div class="blob2">RANDOM CHAOTIC OVERLAP BLOCK {index} WITH CLASHING NEON COLORS AND ZERO VISUAL HIERARCHY OR GRID ALIGNMENT</div>
  <div class="tiny">tiny unreadable corner text {index}</div>
</body></html>"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slop_specs = [
        ("NovaPulse", "AI-POWERED v2.0", "Supercharge your workflow with AI", "Automate operations and unlock exponential productivity in minutes.", "#6366f1", "#a855f7", "#f8fafc", [("Smart Pipelines", "Deploy automated workflows without boilerplate."), ("Realtime Insights", "Track every metric from one unified dashboard."), ("Enterprise Scale", "SOC2 compliant infrastructure built for teams.")]),
        ("FinOrbit", "NEXT-GEN BANKING", "Reimagine treasury for modern teams", "Smart cash management powered by autonomous financial intelligence.", "#2563eb", "#06b6d4", "#f0f9ff", [("Instant Transfers", "Move funds globally with zero hidden fees."), ("Cash Forecasting", "Predict runway across every entity effortlessly."), ("Audit Ready", "Export clean books in one click.")]),
        ("BioSynth", "BIOTECH OS", "Accelerate molecular discovery today", "Unified simulation workspaces built for next-generation lab researchers.", "#059669", "#14b8a6", "#f0fdfa", [("Protein Folding", "Run cloud simulations ten times faster."), ("Assay Tracking", "Capture every experiment cleanly."), ("Team Sharing", "Collaborate across global wet labs.")]),
        ("SolarGrid", "CLEAN ENERGY", "Optimize every watt effortlessly", "Real-time energy routing for distributed commercial solar fleets.", "#ea580c", "#f59e0b", "#fffbeb", [("Load Balancing", "Shift peak demand automatically."), ("Fleet Health", "Spot inverter drift before downtime."), ("Carbon Reports", "Verify offsets automatically.")]),
        ("LegalFlow", "LEGAL TECH", "Close contracts ten times faster", "AI review engines that streamline redlines and risk approvals.", "#be123c", "#f43f5e", "#fff1f2", [("Clause Library", "Standardize terms across jurisdictions."), ("Risk Flags", "Highlight liability gaps instantly."), ("Fast Signoff", "Route approvals to the right owner.")]),
        ("EdSpark", "LEARNING CLOUD", "Transform corporate upskilling forever", "Personalized learning journeys that engage every employee at scale.", "#7c3aed", "#ec4899", "#faf5ff", [("Adaptive Paths", "Tailor lessons to each role automatically."), ("Live Quizzes", "Measure comprehension in real time."), ("Skill Maps", "Visualize team growth quarterly.")]),
    ]

    manifest: list[dict[str, str]] = []
    for i, spec in enumerate(slop_specs):
        fname = f"slop_{i:02d}.html"
        (OUT_DIR / fname).write_text(_ai_slop_page(*spec), encoding="utf-8")
        manifest.append({"id": f"slop_{i:02d}", "group": "ai_slop", "file": fname})

    high_craft_pages = [
        ("craft_00_swiss", _high_craft_swiss_editorial()),
        ("craft_01_brutalist", _high_craft_brutalist_studio()),
        ("craft_02_docs", _high_craft_tech_docs()),
        ("craft_03_dashboard", _high_craft_data_dashboard()),
        ("craft_04_split", _high_craft_split_showcase()),
        ("craft_05_gallery", _high_craft_asymmetric_gallery()),
    ]
    for item_id, html in high_craft_pages:
        fname = f"{item_id}.html"
        (OUT_DIR / fname).write_text(html, encoding="utf-8")
        manifest.append({"id": item_id, "group": "high_craft", "file": fname})

    broken_specs = [
        ("broken_00_swiss", high_craft_pages[0][1], "low_contrast_overlap"),
        ("broken_01_brutalist", high_craft_pages[1][1], "overflow_clip"),
        ("broken_02_docs", high_craft_pages[2][1], "docs_overlap"),
        ("broken_03_dashboard", high_craft_pages[3][1], "sibling_mismatch"),
    ]
    for item_id, base_html, defect_kind in broken_specs:
        fname = f"{item_id}.html"
        (OUT_DIR / fname).write_text(_inject_craft_defects(base_html, defect_kind), encoding="utf-8")
        manifest.append({"id": item_id, "group": "craft_broken", "defect": defect_kind, "file": fname})

    for i in range(4):
        item_id = f"outlier_{i:02d}"
        fname = f"{item_id}.html"
        (OUT_DIR / fname).write_text(_bizarre_outlier(i), encoding="utf-8")
        manifest.append({"id": item_id, "group": "bizarre_outlier", "file": fname})

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} HTML fixtures in {OUT_DIR}")


if __name__ == "__main__":
    main()
