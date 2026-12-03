"""Final clinical Figure 3: fixed-capacity case yield and absolute-risk calibration.

Two rows, three cohorts, one canvas (170 x 138 mm), house style of Figures 1-2.

(a-c) Share of all future ADL-difficulty cases that reaches assessment when the
      highest-risk 10% or 20% of the eligible population is selected, using models
      trained in the other two cohorts (leave-one-source-out). The ceiling is 100%
      and a faint dotted pair of lines marks what random selection of the same
      share of people would cover (10% and 20%), so a gain is read against both
      limits rather than against the background model alone. The paired
      T-minus-R difference at 20% capacity is printed beside the T row; its
      interval is in Supplementary Table S13.

(d-f) Decile calibration of the same unchanged questionnaire model in the same
      receiving cohort: mean predicted against observed ADL-difficulty risk, with
      the identity line, calibration slope and CITL from clinical_performance.csv.

Measurement tiers (grip, recall, both) are not plotted: their case yields are in
Supplementary Table S13, where all paired intervals include zero.

Every plotted value is written to figures/fig3_clinical_capacity_values.csv.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MOD = Path(__file__).resolve().parents[1]
RESULTS = MOD / 'results'
FIGURES = MOD / 'figures'
sys.path.insert(0, str(MOD / 'scripts'))
from main12_style import (INK, INK2, MUTED, GRID, COH, MK, CLAB, PT_TITLE, PT_ROW,
                          PT_AXIS, PT_TICK, PT_LEG, PT_VAL_SM, canvas, clean,
                          panel_letter)

SOURCES = ['CHARLS', 'ELSA', 'HRS']
LABELS = {'CHARLS': 'China', 'ELSA': 'England', 'HRS': 'USA'}


def main():
    cap = pd.read_csv(RESULTS / 'clinical_capacity.csv')
    cap = cap[(cap.protocol == 'LOSO') & (cap.population == 'Q_complete')]
    pair = pd.read_csv(RESULTS / 'clinical_paired_capacity.csv')
    pair = pair[(pair.protocol == 'LOSO') & (pair.population == 'Q_complete')]
    dec = pd.read_csv(RESULTS / 'clinical_deciles.csv')
    dec = dec[(dec.protocol == 'LOSO') & (dec.population == 'Q_complete')]
    perf = pd.read_csv(RESULTS / 'clinical_performance.csv')
    perf = perf[(perf.protocol == 'LOSO') & (perf.population == 'Q_complete')
                & (perf.model == 'Q')].set_index('source')

    fig = canvas(170, 138)
    gs = fig.add_gridspec(2, 3, left=0.088, right=0.978, top=0.865, bottom=0.098,
                          wspace=0.26, hspace=0.72)

    rows, plotted = [], []

    # ---------------------------------------------------------- row 1: capacity
    for col, src in enumerate(SOURCES):
        ax = fig.add_subplot(gs[0, col])
        g = cap[cap.source == src]
        n = int(g.n.iloc[0])
        events = int(g.events.iloc[0])
        ax.set_title(f'{LABELS[src]} (n = {n:,})\n{1000 * events / n:.0f} cases per 1,000',
                     fontsize=PT_TITLE, pad=4, loc='left', linespacing=1.3)
        for c in (10, 20):
            ax.axvline(c, color='#B8B8B8', lw=0.7, ls=(0, (2, 2)), zorder=1)
        for j, model in enumerate(['R', 'T', 'Q']):
            for c, marker, offset, hollow in [(0.1, 'o', 0.15, True),
                                              (0.2, 's', -0.15, False)]:
                r = g[(g.model == model) & (np.isclose(g.capacity, c))].iloc[0]
                v, lo, hi = 100 * r.share_cases, 100 * r.share_cases_lo, 100 * r.share_cases_hi
                y = 2 - j + offset
                ax.plot([lo, hi], [y, y], color=COH[src], lw=1.0,
                        solid_capstyle='butt', zorder=4)
                for xv in (lo, hi):
                    ax.plot([xv, xv], [y - 0.06, y + 0.06], color=COH[src], lw=0.9,
                            zorder=4)
                ax.plot(v, y, marker, ms=4.6, color='white' if hollow else COH[src],
                        markeredgecolor=COH[src], markeredgewidth=0.9, zorder=5)
                rows.append((f'{LABELS[src]} share of future cases covered %', model,
                             f'{100 * c:.0f}%', round(float(v), 1), round(float(lo), 1),
                             round(float(hi), 1)))
                plotted.append(r.to_dict())
        # Paired gain of the two-item strategy over background, at 20% capacity.
        d = pair[(pair.source == src) & (pair.reference == 'R') & (pair.model == 'T')
                 & (np.isclose(pair.capacity, 0.2))].iloc[0]
        t20 = g[(g.model == 'T') & (np.isclose(g.capacity, 0.2))].iloc[0]
        ax.text(100 * t20.share_cases_hi + 2.0, 1 - 0.15,
                f'+{100 * d.d_share_cases:.1f} pp', fontsize=PT_VAL_SM, color=INK2,
                ha='left', va='center', zorder=6)
        rows.append((f'{LABELS[src]} paired T-R share at 20% (pp)', 'T-R', '',
                     round(100 * float(d.d_share_cases), 2),
                     round(100 * float(d.d_share_cases_lo), 2),
                     round(100 * float(d.d_share_cases_hi), 2)))
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(['R', 'T', 'Q'], fontsize=PT_ROW)
        ax.set_ylim(-1.85, 2.62)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis='x', color=GRID, alpha=0.55, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        if col == 0:
            ax.text(1, -1.02, 'dotted = random selection of the same share',
                    fontsize=PT_VAL_SM - 0.5, color=MUTED, ha='left', va='center')
            ax.text(1, -1.55, 'circle = 10% capacity, square = 20%',
                    fontsize=PT_VAL_SM - 0.5, color=MUTED, ha='left', va='center')
        if col == 1:
            ax.set_xlabel('future ADL cases reaching assessment\n(% of all future cases)',
                          fontsize=PT_AXIS, labelpad=2, linespacing=1.25)
        clean(ax, left=False, bottom=True)
        ax.tick_params(axis='y', length=0, pad=6)
        panel_letter(ax, 'abc'[col], dx=-0.20, dy=1.35)

    # -------------------------------------------------------- row 2: calibration
    for col, src in enumerate(SOURCES):
        ax = fig.add_subplot(gs[1, col])
        d = dec[(dec.source == src) & (dec.model == 'Q')].sort_values('decile')
        ax.plot([0, 0.45], [0, 0.45], color='#BFBFBF', lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot(d.mean_predicted, d.mean_observed, '-', color=COH[src], lw=1.0, zorder=3)
        ax.plot(d.mean_predicted, d.mean_observed, MK[src], ms=4.0, color=COH[src],
                markeredgecolor='white', markeredgewidth=0.5, zorder=4)
        for _, r in d.iterrows():
            rows.append((f'{LABELS[src]} calibration decile predicted risk', int(r.decile),
                         int(r.n), round(float(r.mean_predicted), 4),
                         round(float(r.mean_observed), 4)))
        ax.set_box_aspect(1)
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, 0.45)
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_yticks([0, 0.2, 0.4])
        ax.set_xticklabels(['0', '0.2', '0.4'])
        ax.set_yticklabels(['0', '0.2', '0.4'] if col == 0 else [])
        p = perf.loc[src]
        ax.text(0.05, 0.955, f'slope {p.cal_slope:.2f}\nCITL {p.citl:+.2f}',
                transform=ax.transAxes, fontsize=PT_LEG, color=INK2, ha='left',
                va='top', linespacing=1.3)
        ax.set_title(f'{LABELS[src]}, questionnaire model', fontsize=PT_TITLE,
                     pad=4, loc='left')
        if col == 1:
            ax.set_xlabel('predicted two-year ADL-difficulty risk', fontsize=PT_AXIS,
                          labelpad=3)
        if col == 0:
            ax.set_ylabel('observed risk', fontsize=PT_AXIS, labelpad=4)
        clean(ax, left=True, bottom=True)
        ax.tick_params(axis='both', labelsize=PT_TICK)
        panel_letter(ax, 'def'[col], dx=-0.19, dy=1.11)

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'fig3_clinical_capacity.png', dpi=300, facecolor='white')
    fig.savefig(FIGURES / 'fig3_clinical_capacity.pdf', facecolor='white')
    fig.canvas.draw()
    sizes = sorted({t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
                    if t.get_text().strip() and t.get_visible()})
    print('font sizes used:', sizes)
    pd.DataFrame(plotted).to_csv(FIGURES / 'fig3_clinical_capacity_values.csv', index=False)
    (RESULTS / 'clinical_figure_manifest.json').write_text(json.dumps({
        'width_mm': 170, 'height_mm': 138,
        'panels': {'a-c': 'share of future ADL cases covered at 10%/20% capacity (LOSO)',
                   'd-f': 'decile calibration of Q (LOSO)'},
        'source': ['clinical_capacity.csv', 'clinical_paired_capacity.csv',
                   'clinical_deciles.csv', 'clinical_performance.csv'],
        'protocol': 'LOSO', 'x_metric_row1': 'share_cases',
        'interval': 'conditional fixed-prediction bootstrap'}, indent=2), encoding='utf-8')
    plt.close(fig)


if __name__ == '__main__':
    main()
