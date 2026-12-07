"""Standalone, source-pinned scientific figures; no replay or model imports."""
from pathlib import Path
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import math
import sys

BASE = Path('/Volumes/Data/test/recover-before-fuse/stage2-mechanism-diagnostics-20261025')
OUT = BASE / 'layout-v2'
sys.path.insert(0, str(BASE / 'plot-python'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parent
PHYSICAL = ROOT / 'stage2-physical-event-inputs-20261011'
READBACK = PHYSICAL / 'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
BLUE, ORANGE, INK = '#28649C', '#B76A16', '#30343B'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def dump(name, value):
    p = OUT / name
    assert not p.exists()
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def save(fig, stem):
    for extension in ('png', 'svg'):
        p = OUT / (stem + '.' + extension)
        assert not p.exists()
        fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)


def main():
    assert not sys.flags.optimize
    pins = load(OUT / 'source-pins.json')
    for row in pins['sources']:
        p = Path(row['path'])
        assert p.stat().st_size == row['bytes'] and sha(p) == row['sha256']
    masses = load(PHYSICAL / 'fallback-exact-omitted-mass-diagnosis-20261012.json')
    risks = load(PHYSICAL / 'all-events-full-posterior-active-action-comparison-20261012.json')
    for name, digest in masses['inputs_sha256'].items():
        assert sha(READBACK / name) == digest
    assert sha(READBACK / 'independent-all-events-global-root-marginal-admission.json') == risks['input_marginal_sha256']
    assert masses['threshold'] == .05
    mass_by_case = {r['case']: r for r in masses['reports']}
    risk_by_case = {r['case']: r for r in risks['reports']}
    cases = [('physical_path_crossing', 'Crossing fixture'),
             ('geometric_occlusion_reappearance', 'Occlusion / reappearance fixture')]
    plotted = []
    for case, _ in cases:
        mr, rr = mass_by_case[case]['events'], risk_by_case[case]['events']
        assert len(mr) == len(rr) == 21
        assert [r['event_id'] for r in mr] == [r['event_id'] for r in rr]
        for ordinal, (m, r) in enumerate(zip(mr, rr)):
            assert m['fallback'] == r['fallback'] == (ordinal > 0)
            for x in (m['reported_eta'], m['exact_omitted_mass'], r['selected_risk'], r['best_active_risk']):
                assert math.isfinite(x) and 0 <= x <= 1
            assert m['reported_eta'] + 1e-12 >= m['exact_omitted_mass']
            assert abs(r['selected_risk'] - r['best_active_risk'] - r['selected_minus_best_active']) < 1e-12
            plotted.append(dict(case=case, event_ordinal=ordinal, event_id=m['event_id'],
                                fallback=m['fallback'], omitted_mass=m['exact_omitted_mass'],
                                reported_eta=m['reported_eta'], selected_model_risk=r['selected_risk'],
                                best_active_model_risk=r['best_active_risk']))
    assert len(plotted) == 42 and sum(r['fallback'] for r in plotted) == 40
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelcolor': INK, 'text.color': INK,
                         'axes.edgecolor': '#8C929A', 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.975, bottom=.20, top=.85, hspace=.34, wspace=.20)
    fig.suptitle('Fixed physical-scene fixtures: posterior mass and saved-output model risk', fontsize=14, y=.96)
    fig.text(.075, .90, 'Two fixed synthetic fixtures; 21 events each; original active limit 4 and threshold 0.05.', fontsize=10)
    for row, (case, title) in enumerate(cases):
        values = [r for r in plotted if r['case'] == case]
        xs = [r['event_ordinal'] for r in values]
        for ax in axes[row]:
            ax.axvspan(.5, 20.5, color='#E6E8EB', alpha=.5, zorder=0)
            ax.set(xlim=(-.25, 20.25), ylim=(0, 1.025))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.grid(axis='y', color='#DCE0E5', linewidth=.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9)
        ax = axes[row, 0]
        ax.plot(xs, [r['reported_eta'] for r in values], color=BLUE, linewidth=1.8,
                marker='o', markersize=3, label='Reported omitted-mass upper bound')
        ax.plot(xs, [r['omitted_mass'] for r in values], color=ORANGE, linestyle='--',
                linewidth=1.6, marker='x', markersize=4, label='Independent omitted mass')
        ax.axhline(.05, color=INK, linestyle=':', linewidth=1.2, label='Original 5% threshold')
        ax.set_title(title + ' — omitted mass', fontsize=11, loc='left')
        ax.set_ylabel('Posterior mass')
        ax.legend(loc='upper left', fontsize=8, frameon=False)
        ax = axes[row, 1]
        ax.plot(xs, [r['selected_model_risk'] for r in values], color=ORANGE, linewidth=1.8,
                marker='o', markersize=3, label='Selected saved output')
        ax.plot(xs, [r['best_active_model_risk'] for r in values], color=BLUE, linestyle='--',
                linewidth=1.8, marker='x', markersize=4, label='Best active action at same saved history')
        ax.set_title(title + ' — full-posterior model risk', fontsize=11, loc='left')
        ax.set_ylabel('Model root-Hamming risk')
        ax.legend(loc='center', bbox_to_anchor=(.55, .50), fontsize=8, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel('Event index in original fixed schedule')
    fig.text(.075, .12, 'Grey span: all 20 post-initial events per fixture selected fallback; independent SQLite ancestry checks found no output recovery.', fontsize=9)
    fig.text(.075, .085, 'Risk compares actions at saved histories; it does not predict a changed trajectory. Omitted mass uses saved independent DP / Decimal checks.', fontsize=9)
    fig.text(.075, .05, 'Synthetic model evidence only: no physical identity-error claim, no same-resource comparison, and no full F or A–K acceptance.', fontsize=9)
    save(fig, 'fixed-physical-fixtures-negative-evidence')

    witness = load(ROOT / 'recovery-causal-witness-reproducible-20261012.json')
    legal = load(ROOT / 'recovery-witness-independent-legal-risk-20261012.json')
    assert legal['input_sha256'] == sha(ROOT / 'recovery-causal-witness-reproducible-20261012.json')
    assert witness['old_rows_unchanged'] and witness['old_rows_before'] == witness['old_rows_after']
    assert witness['target_old_history'] not in witness['initial_active']
    assert witness['independent_prefix_cover_count'] == 1 and all(witness['old_prediction_replay_unchanged'])
    assert legal['legal_parent_histories'] == 11 and len(legal['events']) == 3
    events = legal['events']
    assert all(e['beam_action']['legal'] and e['recoverable_action']['legal'] for e in events)
    assert Decimal(events[-1]['recoverable_action']['regret']) == 0
    beam = [float(e['beam_action']['risk']) for e in events]
    recoverable = [float(e['recoverable_action']['risk']) for e in events]
    optimum = [float(e['minimum_legal_model_risk']) for e in events]
    assert len(set(optimum)) == 1
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    fig.subplots_adjust(left=.10, right=.96, bottom=.29, top=.80)
    xs = [0, 1, 2]
    ax.bar([x-.18 for x in xs], beam, width=.33, color=BLUE, label='Irreversible Top1')
    ax.bar([x+.18 for x in xs], recoverable, width=.33, facecolor='white', edgecolor=ORANGE,
           hatch='///', linewidth=1.5, label='Recoverable output')
    ax.axhline(optimum[0], color=INK, linestyle=':', linewidth=1.2, label='Minimum over all 11 legal histories')
    for x, a, z in zip(xs, beam, recoverable):
        ax.text(x-.18, a+.015, f'{a:.1%}', ha='center', fontsize=9)
        ax.text(x+.18, z+.015, f'{z:.1%}' if z > 1e-6 else '<0.000001%', ha='center', fontsize=9)
    ax.set(xticks=xs, xticklabels=['0', '1', '2'], ylim=(0, .68),
           xlabel='Refinement iteration with the same five observations', ylabel='Full-posterior model root-Hamming risk')
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', color='#DCE0E5', linewidth=.6)
    ax.set_axisbelow(True)
    fig.suptitle('Separate five-node synthetic causal recovery witness', fontsize=14, y=.95)
    fig.text(.10, .855, 'Prior target branch: absent from retained active set, covered exactly once by the previous frontier.', fontsize=9)
    ax.legend(loc='upper right', fontsize=8, frameon=False)
    fig.text(.10, .17, 'Old factors and old predictions are unchanged. The final recovered action attains minimum model risk.', fontsize=9)
    fig.text(.10, .12, 'Decimal80 enumeration: 11 legal histories. Different search contracts; no same-resource comparison.', fontsize=9)
    fig.text(.10, .07, 'Separate synthetic fixture only; it does not erase the 42-event negatives or prove real-data benefit.', fontsize=9)
    save(fig, 'separate-five-node-causal-witness')
    dump('plotted-values.json', dict(physical_fixed_events=plotted, separate_synthetic_witness=events,
                                   scientific_runtime_or_inputs_changed=False, numeric_experiments_repeated=False))
    artifacts = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(OUT.iterdir())
                 if p.is_file() and p.suffix in ('.svg', '.png', '.json') and p.name != 'figure-manifest.json']
    dump('figure-manifest.json', dict(renderer=str(Path(__file__)), renderer_sha256=sha(Path(__file__)),
                                    artifacts=artifacts, matplotlib=matplotlib.__version__,
                                    plot_dependencies={d.metadata['Name']: d.version for d in importlib.metadata.distributions(path=[str(BASE / 'plot-python')])},
                                    source_count=len(pins['sources']), physical_events=42, fallback_events=40,
                                    separate_positive_fixture_nodes=5, real_data_acceptance=False,
                                    same_resource_acceptance=False, full_F_accepted=False, full_A_K_accepted=False,
                                    visual_inspection_pending=True))
    print(json.dumps({'output':str(OUT), 'source_pins_passed':True, 'physical_events':42, 'positive_legal_histories':11, 'figures':2}))


if __name__ == '__main__':
    main()
