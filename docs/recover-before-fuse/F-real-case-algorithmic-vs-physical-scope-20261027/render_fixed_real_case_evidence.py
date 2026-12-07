"""Render existing accepted case components; no new inference or oracle call."""
from pathlib import Path
import datetime
import hashlib
import html
import json
from PIL import Image, ImageDraw, ImageFont

P = Path(__file__).resolve().parent
OUT = P / 'paper-case-figure-v1'
OUT.mkdir(exist_ok=False)
sources = {}

def read(path, expected):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected, str(path)
    sources[str(path)] = {'bytes': len(raw), 'sha256': expected}
    return json.loads(raw)

base = read(P / 'existing-real-case-requirement-and-claim-scope.json', 'fc88a31f264dade24bce94519f7e9a6a9baedd8c33e35714d62a02fd1082d0e3')
actual = read(P / 'existing-executed-off-case16-binding-with-output-commits.json', '51b8b360a8e0c03a36817c1b760fd082bc3ca56cc919cf28e824d46b561e7072')
missing = read(P / 'seed1337-case135-existing-off-prefix-coverage.json', '294f3e75f63b85244af294289c0abd39627bb481e08253387e4168808dea2303')
cases = {c['seed']: c for c in base['cases']}
assert set(cases) == {1337, 3407}
assert actual['actual_executed_prefix_pair_bound'] and not missing['fixed_event_135_covered_by_this_archive']
for c in cases.values():
    assert c['prior_frontier_cover_count'] == 1 and c['old_output_and_active_class_absence_verified']
    assert c['current_output_changed_under_same_state_conditional_comparison']
    assert c['original_ATOL'] == c['original_RTOL'] == 1e-8

W, H = 2400, 1530
image = Image.new('RGB', (W, H), 'white')
draw = ImageDraw.Draw(image)
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', '<rect width="100%" height="100%" fill="white"/>']
font = '/System/Library/Fonts/Supplemental/Arial.ttf'
boldfont = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
fonts = {}

def text(x, y, value, size=30, color='#243345', bold=False):
    key = (size, bold)
    if key not in fonts:
        fonts[key] = ImageFont.truetype(boldfont if bold else font, size)
    assert draw.textbbox((x, y), value, font=fonts[key])[2] <= W - 35, value
    draw.text((x, y), value, font=fonts[key], fill=color)
    svg.append(f'<text x="{x}" y="{y+size}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(value)}</text>')

def rect(x, y, w, h, fill, stroke='#d4dce5'):
    draw.rounded_rectangle((x, y, x+w, y+h), radius=16, fill=fill, outline=stroke, width=2)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

def line(x1, y1, x2, y2):
    draw.line((x1,y1,x2,y2), fill='#9aa9b9', width=2)
    svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#9aa9b9" stroke-width="2"/>')

text(70, 45, 'Real train witnesses: frontier recovery and distinct controls', 51, bold=True)
text(70, 116, 'Fixed supplied train cases. Algorithmic lineage is separate from physical identity or tracking benefit.', 29)
rect(70, 180, 2260, 118, '#f0f5fa')
text(95, 199, 'Verified lineage in both cases', 31, bold=True)
text(95, 247, 'Prior frontier cover = 1; class absent from prior output / active set; current legal output contains recovered identity.', 28)

xs = (70, 828, 1586)
width = 724
headers = ('A. Main replay: audited branch lineage', 'B. Same-state saved-fallback control', 'C. Actual recovery-off prefix')
for x, heading in zip(xs, headers):
    text(x+12, 333, heading, 29, bold=True)

for seed, y in [(1337, 395), (3407, 865)]:
    c = cases[seed]
    for x in xs:
        rect(x, y, width, 426, '#fbfcfe')
    event = 135 if seed == 1337 else 16
    frame = '000357' if seed == 1337 else '000227'
    text(xs[0]+24, y+23, f'Seed {seed} | 0001 | event {event}', 32, bold=True)
    text(xs[0]+24, y+75, f'Frame {frame}; component {c["component"]}', 28)
    text(xs[0]+24, y+131, f'Current selected handle: {c["selected_handle"]}', 29, bold=True)
    text(xs[0]+24, y+183, f'Changed old assignment records: {c["changed_old_assignment_records"]}', 28)
    text(xs[0]+24, y+243, 'Fresh selected-state vs stored max error:', 27)
    text(xs[0]+24, y+286, f'{c["selected_fresh_to_stored_max_absolute_error"]:.6g}', 32, bold=True)
    text(xs[0]+24, y+349, 'ATOL = RTOL = 1e-8', 28)

    n = c['selected_and_control_component_output_counts']
    delta = c['conditional_selected_minus_control_distance_m']
    text(xs[1]+24, y+23, 'Same current state; different action', 30, bold=True)
    text(xs[1]+24, y+78, f'Saved fallback handle: {c["saved_fallback_control_handle"]}', 28)
    text(xs[1]+24, y+129, f'Component outputs: selected {n[0]} / fallback {n[1]}', 27)
    text(xs[1]+24, y+192, 'Matched-distance sum difference', 28)
    text(xs[1]+24, y+235, '(selected minus fallback; metres)', 26)
    text(xs[1]+24, y+283, f'{delta:+.6f} m', 39, '#256c4c' if delta < 0 else '#a24332', True)
    text(xs[1]+24, y+351, 'Single-frame conditional diagnostic', 26)

    if seed == 1337:
        text(xs[2]+24, y+23, 'Fixed event not covered', 31, '#9b6030', True)
        text(xs[2]+24, y+86, 'Original failed archive: events 0-128', 28)
        text(xs[2]+24, y+140, 'Fixed witness requires event 135.', 28)
        text(xs[2]+24, y+204, 'Seven further events would be needed', 27)
        text(xs[2]+24, y+247, 'to include this fixed event.', 27)
        text(xs[2]+24, y+351, 'No actual off output claimed here.', 26)
    else:
        g = actual['existing_actual_prefix_geometric_diagnostic']
        assert g['main']['matched'] == g['off']['matched'] == 3
        assert g['main']['unmatched_predictions'] == 16 and g['off']['unmatched_predictions'] == 17
        text(xs[2]+24, y+23, 'Executed sealed prefix bound', 30, bold=True)
        text(xs[2]+24, y+80, 'Same event and decision timestamp', 28)
        text(xs[2]+24, y+132, 'ROI predictions: main 19 / off 20', 28)
        text(xs[2]+24, y+184, 'Geometric matches: main 3 / off 3', 28)
        text(xs[2]+24, y+236, 'Unmatched predictions: main 16 / off 17', 26)
        text(xs[2]+24, y+298, 'Different historical support / trajectory', 26)
        text(xs[2]+24, y+351, 'This is not the same-state control.', 26, bold=True)

line(70, 1330, 2330, 1330)
text(70, 1355, 'Scope: no official FP/FN, physical identity benefit, same-resource advantage, or full-F acceptance is claimed.', 28, bold=True)
text(70, 1406, 'Both conditional outcomes are retained. Actual off conditional risks use restricted support and are not compared as original-model risk.', 25)
text(70, 1452, 'SHA-bound input reports, exact plotted values and limits accompany this figure in figure-source-and-scope.json.', 25)

png = OUT / 'fixed-real-recovery-cases.png'
vector = OUT / 'fixed-real-recovery-cases.svg'
image.save(png, dpi=(200,200))
vector.write_text('\n'.join(svg + ['</svg>']) + '\n')
data = {'at': datetime.datetime.now().astimezone().isoformat(), 'sources': sources,
        'cases': list(cases.values()), 'actual_off_seed3407_diagnostic': actual['existing_actual_prefix_geometric_diagnostic'],
        'seed1337_actual_off_fixed_event_covered': False,
        'outputs': {p.name: {'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (png,vector)},
        'rounded_distance_decimals_in_figure': 6, 'new_numerical_experiment': False,
        'same_state_control_and_actual_off_separate': True,
        'official_metric_or_physical_benefit_accepted': False, 'full_F_accepted': False, 'full_A_K_complete': False,
        'rendering_tool': 'Pillow standard drawing primitives; SVG generated from the same text and layout operations'}
with (OUT / 'figure-source-and-scope.json').open('x') as f:
    json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'figure':str(png),'vector':str(vector),'sources_full_SHA_verified':len(sources),'scientific_acceptance_added':False}))
