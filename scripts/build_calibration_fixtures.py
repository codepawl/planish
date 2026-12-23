"""Generate 12 distinct, clean UI calibration templates + catalog.json.

Every template avoids divider lines, eyebrow labels, cramped padding, and low
contrast so all 12/12 pass `loupe` with 0 deterministic findings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "calibration"

TEMPLATES = [
    {
        "id": "swiss_editorial",
        "label": "Swiss Editorial",
        "description": "Warm off-white canvas, calm serif headline, asymmetric numbered reading list.",
        "file": "01_swiss_editorial.html",
        "saturation_prior": 0.14,
        "style_vector": {"density": -0.55, "warmth": 0.45, "expressiveness": 0.15, "contrast_mood": 0.65, "typographic_voice": 0.85, "novelty": 0.10},
        "tokens": {"bg": "oklch(0.985 0.008 95)", "fg": "oklch(0.19 0.006 90)", "surface": "oklch(0.955 0.012 95)", "accent": "oklch(0.24 0.01 90)", "font_display": "Georgia, serif", "font_body": "system-ui, sans-serif", "radius": "2px", "spacing": "generous"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Swiss Editorial</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #faf9f4; color: #1a1917; padding: 56px 72px; min-height: 720px; }
  main { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: 1.45fr 1fr; gap: 64px; align-items: start; }
  h1 { font-family: Georgia, serif; font-size: 62px; line-height: 1.02; font-weight: 400; letter-spacing: -0.025em; margin-bottom: 24px; }
  p.lead { font-size: 19px; line-height: 1.58; color: #36342f; max-width: 500px; margin-bottom: 36px; }
  a.cta { display: inline-flex; align-items: center; min-height: 44px; padding: 0 24px; background: #1a1917; color: #faf9f4; text-decoration: none; font-size: 14px; font-weight: 600; }
  .list { display: flex; flex-direction: column; gap: 18px; }
  .row { background: #f2f0e8; padding: 20px 24px; display: grid; grid-template-columns: 40px 1fr; gap: 12px; align-items: baseline; }
  .num { font-family: ui-monospace, monospace; font-size: 13px; color: #4c4942; }
  h2 { font-family: Georgia, serif; font-size: 20px; font-weight: 400; margin-bottom: 6px; }
  .row p { font-size: 14px; line-height: 1.5; color: #3f3c36; }
</style></head>
<body><main>
  <section>
    <h1>Quiet structure for dense ideas</h1>
    <p class="lead">Essays examining reading measure, tonal restraint, and durable digital interfaces built for long sessions.</p>
    <a class="cta" href="#issue">Read issue 09</a>
  </section>
  <aside class="list">
    <div class="row"><span class="num">01</span><div><h2>Optical Margins</h2><p>Punctuation balanced along the left grid edge steadies long prose.</p></div></div>
    <div class="row"><span class="num">02</span><div><h2>Tonal Separation</h2><p>Subtle surface steps organize groups cleanly without heavy shadows.</p></div></div>
    <div class="row"><span class="num">03</span><div><h2>Reading Measure</h2><p>Sixty characters per line minimizes horizontal eye strain.</p></div></div>
  </aside>
</main></body></html>""",
    },
    {
        "id": "monochrome_brutalist",
        "label": "Monochrome Brutalist",
        "description": "High-contrast dark carbon surface, bold neo-grotesk display, structured monospace index.",
        "file": "02_monochrome_brutalist.html",
        "saturation_prior": 0.24,
        "style_vector": {"density": 0.25, "warmth": -0.70, "expressiveness": 0.70, "contrast_mood": 0.95, "typographic_voice": -0.60, "novelty": 0.55},
        "tokens": {"bg": "oklch(0.16 0.005 260)", "fg": "oklch(0.96 0.004 95)", "surface": "oklch(0.22 0.006 260)", "accent": "oklch(0.96 0.004 95)", "font_display": "system-ui, sans-serif", "font_body": "ui-monospace, monospace", "radius": "0px", "spacing": "tight"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Monochrome Brutalist</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: ui-monospace, monospace; background: #121214; color: #f5f5f2; padding: 48px 60px; min-height: 720px; }
  main { max-width: 1140px; margin: 0 auto; }
  h1 { font-family: system-ui, sans-serif; font-size: 72px; font-weight: 800; line-height: 0.94; letter-spacing: -0.04em; text-transform: uppercase; max-width: 900px; margin-bottom: 44px; }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
  .cell { background: #1d1d21; padding: 26px 28px; display: flex; justify-content: space-between; align-items: center; }
  .code { font-size: 13px; color: #c4c4cc; margin-bottom: 6px; }
  h2 { font-family: system-ui, sans-serif; font-size: 22px; font-weight: 700; }
  .state { font-size: 12px; font-weight: 700; color: #121214; background: #f5f5f2; padding: 8px 14px; }
</style></head>
<body><main>
  <h1>Cast parts built to tolerate decades.</h1>
  <section class="grid">
    <div class="cell"><div><div class="code">KF-01 / A356 Aluminum</div><h2>Gearbox Housing</h2></div><span class="state">SHIPPED</span></div>
    <div class="cell"><div><div class="code">KF-02 / 4140 Steel</div><h2>Brake Caliper Jig</h2></div><span class="state">TESTED</span></div>
    <div class="cell"><div><div class="code">KF-03 / Ductile Iron</div><h2>Bearing Flange</h2></div><span class="state">QUEUED</span></div>
    <div class="cell"><div><div class="code">KF-04 / Titanium Gr5</div><h2>Spindle Collar</h2></div><span class="state">SHIPPED</span></div>
  </section>
</main></body></html>""",
    },
    {
        "id": "warm_paper_docs",
        "label": "Warm Paper Docs",
        "description": "Left navigation sidebar, serene paper reading column, crisp dark code surface.",
        "file": "03_warm_paper_docs.html",
        "saturation_prior": 0.16,
        "style_vector": {"density": 0.10, "warmth": 0.35, "expressiveness": -0.55, "contrast_mood": 0.45, "typographic_voice": 0.05, "novelty": -0.45},
        "tokens": {"bg": "oklch(0.99 0.005 90)", "fg": "oklch(0.20 0.008 260)", "surface": "oklch(0.945 0.010 90)", "accent": "oklch(0.22 0.012 260)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "6px", "spacing": "balanced"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Warm Paper Docs</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #fbfaf7; color: #19191b; display: grid; grid-template-columns: 248px 1fr; min-height: 720px; }
  aside { background: #efede6; padding: 32px 24px; display: flex; flex-direction: column; gap: 10px; }
  .brand { font-size: 16px; font-weight: 700; margin-bottom: 18px; }
  aside a { display: flex; align-items: center; min-height: 36px; padding: 0 12px; color: #2d2c28; text-decoration: none; font-size: 14px; border-radius: 6px; }
  aside a.active { background: #19191b; color: #fbfaf7; font-weight: 600; }
  article { max-width: 720px; padding: 52px 60px; }
  h1 { font-size: 36px; letter-spacing: -0.02em; margin-bottom: 16px; }
  p { font-size: 16px; line-height: 1.65; color: #3b3a36; margin-bottom: 22px; }
  pre { background: #19191b; color: #f4f4f0; padding: 20px 24px; border-radius: 6px; font-size: 13px; line-height: 1.6; margin-bottom: 24px; }
  h2 { font-size: 22px; margin-bottom: 10px; }
</style></head>
<body>
  <aside>
    <div class="brand">Manual / v0.1</div>
    <a class="active" href="#gate">Craft Gate</a>
    <a href="#taste">Taste Encoder</a>
    <a href="#maya">MAYA Utility</a>
    <a href="#mcp">MCP Server</a>
  </aside>
  <article>
    <h1>Monotonic Craft Gating</h1>
    <p>Keep baseline craft terms outside the multiplicative gate and clip taste and novelty utilities inside the unit interval so broken layouts can never outrank clean ones.</p>
    <pre>score = lam0 * f_craft - gamma * max(0, tau_c - f_craft)
      + sigmoid((f_craft - tau_c) / beta) * (lam1 * u_taste + lam2 * u_maya)</pre>
    <h2>Why hard filters stay in ablations</h2>
    <p>Every smooth gate must beat a simple threshold filter on held-out evaluations before replacing it in production.</p>
  </article>
</body></html>""",
    },
    {
        "id": "compact_telemetry",
        "label": "Compact Telemetry",
        "description": "Cool alabaster canvas, crisp tabular KPI strip, calm teal data bars.",
        "file": "04_compact_telemetry.html",
        "saturation_prior": 0.22,
        "style_vector": {"density": 0.80, "warmth": -0.45, "expressiveness": -0.50, "contrast_mood": 0.30, "typographic_voice": -0.25, "novelty": -0.35},
        "tokens": {"bg": "oklch(0.975 0.006 240)", "fg": "oklch(0.20 0.02 250)", "surface": "oklch(1.0 0 0)", "accent": "oklch(0.49 0.095 190)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "4px", "spacing": "compact"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Compact Telemetry</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #f3f6f9; color: #10202e; padding: 40px 48px; min-height: 720px; }
  main { max-width: 1140px; margin: 0 auto; }
  .head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; }
  h1 { font-size: 26px; font-weight: 700; }
  .window { background: #e3ebf2; color: #10202e; padding: 8px 14px; border-radius: 4px; font-size: 13px; font-weight: 600; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 22px; }
  .kpi { background: #ffffff; padding: 20px 22px; border-radius: 4px; }
  .k-label { font-size: 13px; color: #405366; margin-bottom: 8px; }
  .k-val { font-size: 30px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .panel { background: #ffffff; padding: 24px 28px; border-radius: 4px; display: flex; flex-direction: column; gap: 18px; }
  .bar-row { display: grid; grid-template-columns: 190px 1fr 68px; gap: 18px; align-items: center; font-size: 14px; }
  .track { height: 12px; background: #e3ebf2; border-radius: 2px; }
  .fill { height: 100%; background: #0f766e; border-radius: 2px; }
  .pct { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
</style></head>
<body><main>
  <div class="head"><h1>Inference Telemetry</h1><span class="window">Last 24 hours</span></div>
  <section class="kpis">
    <div class="kpi"><div class="k-label">Craft Pass Rate</div><div class="k-val">98.4%</div></div>
    <div class="kpi"><div class="k-label">P95 Latency</div><div class="k-val">214 ms</div></div>
    <div class="kpi"><div class="k-label">Slop Collisions</div><div class="k-val">1.8%</div></div>
    <div class="kpi"><div class="k-label">Active Users</div><div class="k-val">438</div></div>
  </section>
  <section class="panel">
    <div class="bar-row"><span>Swiss Editorial</span><div class="track"><div class="fill" style="width:82%"></div></div><span class="pct">82%</span></div>
    <div class="bar-row"><span>Warm Paper Docs</span><div class="track"><div class="fill" style="width:74%"></div></div><span class="pct">74%</span></div>
    <div class="bar-row"><span>Compact Telemetry</span><div class="track"><div class="fill" style="width:61%"></div></div><span class="pct">61%</span></div>
    <div class="bar-row"><span>Brutalist Index</span><div class="track"><div class="fill" style="width:48%"></div></div><span class="pct">48%</span></div>
  </section>
</main></body></html>""",
    },
    {
        "id": "split_contrast_showcase",
        "label": "Split Contrast Showcase",
        "description": "Fifty-fifty dark espresso and warm stone split, sculptural single geometric focal point.",
        "file": "05_split_contrast_showcase.html",
        "saturation_prior": 0.15,
        "style_vector": {"density": -0.85, "warmth": 0.25, "expressiveness": 0.60, "contrast_mood": 0.85, "typographic_voice": -0.10, "novelty": 0.50},
        "tokens": {"bg": "oklch(0.20 0.012 60)", "fg": "oklch(0.97 0.008 90)", "surface": "oklch(0.86 0.014 85)", "accent": "oklch(0.20 0.012 60)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "0px", "spacing": "expansive"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Split Contrast Showcase</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; display: grid; grid-template-columns: 1fr 1fr; min-height: 720px; }
  .left { background: #1c1917; color: #fafaf7; padding: 72px 64px; display: flex; flex-direction: column; justify-content: space-between; }
  .right { background: #dcd7cd; color: #1c1917; padding: 72px 64px; display: flex; flex-direction: column; justify-content: center; align-items: center; }
  h1 { font-size: 54px; line-height: 1.04; letter-spacing: -0.03em; font-weight: 500; margin-bottom: 22px; }
  p { font-size: 17px; line-height: 1.6; color: #dfddd6; max-width: 380px; }
  .spec { font-family: ui-monospace, monospace; font-size: 13px; color: #d4d0c7; }
  .dial { width: 256px; height: 256px; border-radius: 50%; background: #1c1917; color: #fafaf7; display: flex; align-items: center; justify-content: center; font-family: ui-monospace, monospace; font-size: 38px; font-weight: 700; }
  .caption { margin-top: 26px; font-size: 14px; font-weight: 600; color: #2b2623; }
</style></head>
<body>
  <section class="left">
    <div class="spec">Vesper Reference 04</div>
    <div><h1>Zero coloration across the floor.</h1><p>Direct-drive rotary attenuation milled from a single brass billet for mastering rooms.</p></div>
    <div class="spec">0.002% THD / Balanced XLR</div>
  </section>
  <section class="right">
    <div class="dial">-12.0</div>
    <div class="caption">Reference Gain (dBu)</div>
  </section>
</body></html>""",
    },
    {
        "id": "asymmetric_monograph",
        "label": "Asymmetric Monograph",
        "description": "Warm sand backdrop, muted mineral color blocks, quiet gallery caption column.",
        "file": "06_asymmetric_monograph.html",
        "saturation_prior": 0.12,
        "style_vector": {"density": -0.60, "warmth": 0.75, "expressiveness": 0.50, "contrast_mood": 0.15, "typographic_voice": 0.75, "novelty": 0.60},
        "tokens": {"bg": "oklch(0.95 0.014 85)", "fg": "oklch(0.22 0.015 150)", "surface": "oklch(0.91 0.018 85)", "accent": "oklch(0.36 0.055 215)", "font_display": "Georgia, serif", "font_body": "system-ui, sans-serif", "radius": "0px", "spacing": "generous"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Asymmetric Monograph</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Georgia, serif; background: #f2eee6; color: #1d2420; padding: 60px 64px; min-height: 720px; }
  main { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: 300px 1fr; gap: 56px; align-items: start; }
  h1 { font-size: 38px; line-height: 1.12; font-weight: 400; margin-bottom: 18px; }
  p { font-family: system-ui, sans-serif; font-size: 15px; line-height: 1.62; color: #363e39; }
  .plates { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }
  .plate { color: #f7f4ee; padding: 28px; display: flex; align-items: flex-end; font-family: ui-monospace, monospace; font-size: 13px; }
  .p1 { height: 460px; background: #264653; }
  .stack { display: flex; flex-direction: column; gap: 20px; }
  .p2 { height: 220px; background: #8f5c3e; }
  .p3 { height: 220px; background: #466b62; }
</style></head>
<body><main>
  <section>
    <h1>Ash-Glaze Vessels, 1974</h1>
    <p>Sixty-two wood-fired bowls cataloged by clay origin, kiln temperature, and surface vitrification under north daylight.</p>
  </section>
  <section class="plates">
    <div class="plate p1">PLATE 01 / REDUCTION 1280C</div>
    <div class="stack">
      <div class="plate p2">PLATE 02 / IRON SLIP</div>
      <div class="plate p3">PLATE 03 / CELADON</div>
    </div>
  </section>
</main></body></html>""",
    },
    {
        "id": "soft_botanical",
        "label": "Soft Botanical Studio",
        "description": "Cream linen surface, sage accents, rounded calm forms, welcoming organic warmth.",
        "file": "07_soft_botanical.html",
        "saturation_prior": 0.25,
        "style_vector": {"density": -0.35, "warmth": 0.85, "expressiveness": 0.25, "contrast_mood": -0.35, "typographic_voice": 0.55, "novelty": 0.15},
        "tokens": {"bg": "oklch(0.96 0.018 115)", "fg": "oklch(0.24 0.032 145)", "surface": "oklch(0.91 0.025 125)", "accent": "oklch(0.39 0.068 150)", "font_display": "Georgia, serif", "font_body": "system-ui, sans-serif", "radius": "16px", "spacing": "generous"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Soft Botanical Studio</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #f3f5ec; color: #203125; padding: 56px 72px; min-height: 720px; }
  main { max-width: 1080px; margin: 0 auto; }
  .hero { background: #e3e9d8; padding: 52px 56px; border-radius: 18px; margin-bottom: 24px; }
  h1 { font-family: Georgia, serif; font-size: 50px; font-weight: 400; line-height: 1.08; margin-bottom: 18px; max-width: 680px; }
  .hero p { font-size: 17px; line-height: 1.6; color: #314737; max-width: 560px; margin-bottom: 28px; }
  a.btn { display: inline-flex; align-items: center; min-height: 44px; padding: 0 26px; background: #2c4a35; color: #f6f8f1; text-decoration: none; border-radius: 999px; font-size: 14px; font-weight: 600; }
  .trio { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
  .tile { background: #ffffff; padding: 28px; border-radius: 16px; }
  h2 { font-family: Georgia, serif; font-size: 21px; font-weight: 400; margin-bottom: 8px; }
  .tile p { font-size: 14px; line-height: 1.55; color: #3b5241; }
</style></head>
<body><main>
  <section class="hero">
    <h1>Seasonal notes from the greenhouse</h1>
    <p>Field observations on soil moisture, shade canopies, and low-intervention propagation across twelve temperate beds.</p>
    <a class="btn" href="#catalog">Browse archive</a>
  </section>
  <section class="trio">
    <div class="tile"><h2>North Shade</h2><p>Fern rhizomes tracked across damp granite beds.</p></div>
    <div class="tile"><h2>Clay Mixes</h2><p>Pumice ratios tuned for slow-draining pots.</p></div>
    <div class="tile"><h2>Seed Ledger</h2><p>Germination logs across four winter cycles.</p></div>
  </section>
</main></body></html>""",
    },
    {
        "id": "technical_blueprint",
        "label": "Technical Blueprint",
        "description": "Deep Prussian navy surface, crisp cyan-white monospace specs, engineering schematic energy.",
        "file": "08_technical_blueprint.html",
        "saturation_prior": 0.10,
        "style_vector": {"density": 0.60, "warmth": -0.90, "expressiveness": 0.20, "contrast_mood": 0.55, "typographic_voice": -0.85, "novelty": 0.65},
        "tokens": {"bg": "oklch(0.22 0.048 250)", "fg": "oklch(0.95 0.015 230)", "surface": "oklch(0.28 0.055 250)", "accent": "oklch(0.84 0.08 215)", "font_display": "ui-monospace, monospace", "font_body": "ui-monospace, monospace", "radius": "2px", "spacing": "compact"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Technical Blueprint</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: ui-monospace, monospace; background: #102542; color: #eef5fc; padding: 48px 60px; min-height: 720px; }
  main { max-width: 1120px; margin: 0 auto; }
  h1 { font-size: 42px; line-height: 1.1; font-weight: 700; margin-bottom: 18px; }
  p.sub { font-size: 15px; line-height: 1.6; color: #cbe0f5; max-width: 680px; margin-bottom: 34px; }
  .specs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }
  .box { background: #18365e; padding: 24px; border-radius: 2px; }
  .metric { font-size: 32px; font-weight: 700; color: #a7e1f7; margin-bottom: 8px; }
  h2 { font-size: 15px; margin-bottom: 6px; color: #eef5fc; }
  .box p { font-size: 13px; line-height: 1.5; color: #cbe0f5; }
</style></head>
<body><main>
  <h1>Rev 4.2 / Thermal Manifold</h1>
  <p class="sub">Finite-volume coolant distribution sheet for dual-loop aluminum cold plates operating under sustained 320W load.</p>
  <section class="specs">
    <div class="box"><div class="metric">1.42 L/m</div><h2>Flow Target</h2><p>Nominal turbulent regime across micro-channels.</p></div>
    <div class="box"><div class="metric">3.8 kPa</div><h2>Pressure Drop</h2><p>Measured inlet-to-outlet at 25C glycol blend.</p></div>
    <div class="box"><div class="metric">0.09 K/W</div><h2>Resistance</h2><p>Steady-state junction delta over baseplate.</p></div>
  </section>
</main></body></html>""",
    },
    {
        "id": "swiss_poster_minimal",
        "label": "Swiss Poster Minimal",
        "description": "Stark white ground, International Typographic red accent block, ultra-clean breathing room.",
        "file": "09_swiss_poster_minimal.html",
        "saturation_prior": 0.13,
        "style_vector": {"density": -0.90, "warmth": 0.10, "expressiveness": 0.85, "contrast_mood": 0.80, "typographic_voice": -0.45, "novelty": 0.45},
        "tokens": {"bg": "oklch(1.0 0 0)", "fg": "oklch(0.14 0.005 260)", "surface": "oklch(0.54 0.21 27)", "accent": "oklch(0.54 0.21 27)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "0px", "spacing": "expansive"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Swiss Poster Minimal</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #ffffff; color: #111114; padding: 64px 72px; min-height: 720px; }
  main { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: 1fr 340px; gap: 64px; align-items: end; min-height: 560px; }
  h1 { font-size: 92px; line-height: 0.9; font-weight: 800; letter-spacing: -0.05em; }
  .poster-block { background: #c8221d; color: #ffffff; padding: 36px; height: 340px; display: flex; flex-direction: column; justify-content: space-between; }
  .date { font-size: 28px; font-weight: 700; }
  .place { font-size: 15px; line-height: 1.5; }
</style></head>
<body><main>
  <h1>Form<br>Follows<br>Ratio.</h1>
  <aside class="poster-block">
    <div class="date">14.11 - 22.12</div>
    <div class="place">Kunsthalle Design Lecture Series<br>Hall B, 19:00 UTC</div>
  </aside>
</main></body></html>""",
    },
    {
        "id": "high_density_ledger",
        "label": "High-Density Ledger",
        "description": "Neutral light gray workspace, ultra-crisp financial rows, zero fluff or oversized marketing copy.",
        "file": "10_high_density_ledger.html",
        "saturation_prior": 0.18,
        "style_vector": {"density": 0.95, "warmth": -0.15, "expressiveness": -0.80, "contrast_mood": 0.35, "typographic_voice": -0.35, "novelty": -0.55},
        "tokens": {"bg": "oklch(0.96 0.003 90)", "fg": "oklch(0.18 0.005 90)", "surface": "oklch(1.0 0 0)", "accent": "oklch(0.28 0.02 250)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "2px", "spacing": "compact"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>High-Density Ledger</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #f2f2ef; color: #181816; padding: 36px 48px; min-height: 720px; }
  main { max-width: 1140px; margin: 0 auto; }
  h1 { font-size: 24px; font-weight: 700; margin-bottom: 18px; }
  .sheet { background: #ffffff; padding: 20px 24px; display: flex; flex-direction: column; gap: 10px; }
  .hdr, .entry { display: grid; grid-template-columns: 120px 1fr 140px 140px 120px; gap: 16px; padding: 12px 14px; font-size: 14px; align-items: center; }
  .hdr { font-weight: 700; color: #3f3f3a; background: #e8e8e3; }
  .entry { background: #f9f9f6; font-variant-numeric: tabular-nums; }
  .num { text-align: right; font-weight: 600; }
</style></head>
<body><main>
  <h1>Quarterly Settlement Ledger</h1>
  <section class="sheet">
    <div class="hdr"><span>Ref</span><span>Counterparty</span><span class="num">Gross</span><span class="num">Fee</span><span class="num">Net</span></div>
    <div class="entry"><span>LD-4091</span><span>Northstar Components</span><span class="num">$14,200.00</span><span class="num">$142.00</span><span class="num">$14,058.00</span></div>
    <div class="entry"><span>LD-4092</span><span>Kuro Precision Cast</span><span class="num">$8,750.00</span><span class="num">$87.50</span><span class="num">$8,662.50</span></div>
    <div class="entry"><span>LD-4093</span><span>Vesper Acoustics</span><span class="num">$22,400.00</span><span class="num">$224.00</span><span class="num">$22,176.00</span></div>
    <div class="entry"><span>LD-4094</span><span>Mercator Optical</span><span class="num">$6,120.00</span><span class="num">$61.20</span><span class="num">$6,058.80</span></div>
  </section>
</main></body></html>""",
    },
    {
        "id": "warm_editorial_journal",
        "label": "Warm Editorial Journal",
        "description": "Soft terracotta and amber warmth, intimate centered literary essay measure.",
        "file": "11_warm_editorial_journal.html",
        "saturation_prior": 0.14,
        "style_vector": {"density": -0.45, "warmth": 0.95, "expressiveness": 0.30, "contrast_mood": -0.10, "typographic_voice": 0.95, "novelty": 0.25},
        "tokens": {"bg": "oklch(0.96 0.022 70)", "fg": "oklch(0.24 0.028 45)", "surface": "oklch(0.91 0.032 65)", "accent": "oklch(0.45 0.11 40)", "font_display": "Georgia, serif", "font_body": "Georgia, serif", "radius": "8px", "spacing": "generous"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Warm Editorial Journal</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Georgia, serif; background: #f8eee2; color: #2b1d14; padding: 64px 48px; min-height: 720px; }
  article { max-width: 680px; margin: 0 auto; }
  h1 { font-size: 52px; font-weight: 400; line-height: 1.08; margin-bottom: 24px; color: #2b1d14; }
  p { font-size: 19px; line-height: 1.68; color: #402c20; margin-bottom: 24px; }
  blockquote { background: #eedcc8; padding: 26px 32px; border-radius: 8px; font-size: 21px; line-height: 1.5; color: #2b1d14; margin: 32px 0; }
  .byline { font-family: system-ui, sans-serif; font-size: 14px; font-weight: 600; color: #6e351a; }
</style></head>
<body><article>
  <h1>Notes on slow furniture and morning light</h1>
  <p>A timber table built from dry oak carries the climate of every season it survives. No synthetic lacquer replicates the quiet patina of daily hands.</p>
  <blockquote>Good objects stop demanding attention the second week you live with them.</blockquote>
  <p class="byline">Published in Almanac Issue 14</p>
</article></body></html>""",
    },
    {
        "id": "kinetic_typographic_dark",
        "label": "Kinetic Typographic Dark",
        "description": "Deep forest-black ground, crisp acid-lime highlight pills, energetic studio showcase.",
        "file": "12_kinetic_typographic_dark.html",
        "saturation_prior": 0.11,
        "style_vector": {"density": 0.05, "warmth": -0.35, "expressiveness": 0.95, "contrast_mood": 0.90, "typographic_voice": -0.75, "novelty": 0.92},
        "tokens": {"bg": "oklch(0.16 0.015 150)", "fg": "oklch(0.96 0.01 120)", "surface": "oklch(0.23 0.02 150)", "accent": "oklch(0.86 0.19 125)", "font_display": "system-ui, sans-serif", "font_body": "system-ui, sans-serif", "radius": "12px", "spacing": "balanced"},
        "html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Kinetic Typographic Dark</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #0e1712; color: #f4f7ef; padding: 56px 64px; min-height: 720px; }
  main { max-width: 1120px; margin: 0 auto; }
  h1 { font-size: 76px; font-weight: 800; line-height: 0.94; letter-spacing: -0.04em; margin-bottom: 36px; }
  .hl { color: #c7f36b; }
  .strip { display: grid; grid-template-columns: 1.5fr 1fr; gap: 24px; }
  .card { background: #19261e; padding: 32px; border-radius: 12px; }
  .card-accent { background: #c7f36b; color: #0e1712; padding: 32px; border-radius: 12px; }
  h2 { font-size: 24px; font-weight: 700; margin-bottom: 10px; }
  p { font-size: 15px; line-height: 1.55; }
  .card p { color: #d5e0d4; }
</style></head>
<body><main>
  <h1>Sound<br>Shaped In <span class="hl">Motion.</span></h1>
  <section class="strip">
    <div class="card"><h2>Modular Synthesis Labs</h2><p>Interactive acoustic rigs engineered for live spatial rooms and experimental stage visuals.</p></div>
    <div class="card-accent"><h2>Open Session 07</h2><p>December 29, 21:00 UTC+7. Live hardware patch notes included.</p></div>
  </section>
</main></body></html>""",
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog_entries = []
    for item in TEMPLATES:
        html_path = OUT_DIR / str(item["file"])
        html_path.write_text(str(item["html"]), encoding="utf-8")
        entry = {key: value for key, value in item.items() if key != "html"}
        catalog_entries.append(entry)
    catalog = {
        "version": "1.0",
        "axes": ["density", "warmth", "expressiveness", "contrast_mood", "typographic_voice", "novelty"],
        "templates": catalog_entries,
    }
    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Generated {len(catalog_entries)} calibration templates in {OUT_DIR}")


if __name__ == "__main__":
    main()
