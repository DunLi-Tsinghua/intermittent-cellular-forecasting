"""Dense, source-backed budget and forecast panels; no smoothing or interpolation."""

from project_paths import project_path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reference_area_style import (MINT, YELLOW, RED as AREA_RED, BLUE as AREA_BLUE, CYAN,
                                 error_gap, error_line, style as area_style, export)
from matplotlib.ticker import MaxNLocator

def main(budget_only=False, traces_only=False):
    result=json.loads((project_path('acquisition_development_budget_sweep.json')).read_text())
    if traces_only:
        draw_forecast_traces(result, project_path('paper_figures_tables'))
        return
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.59), sharex=True)
        fig.subplots_adjust(left=.091, right=.986, bottom=.127, top=.793, wspace=.20, hspace=.29)
        budgets = [2, 4, 8, 12, 24]
        centers = np.arange(len(budgets))
        policies = [('fixed', MINT, 's', 'Fixed'),
                    ('round_robin', YELLOW, '^', 'Rotating'),
                    ('adaptive', AREA_RED, 'o', 'Age/change')]
        records = []
        legend = []
        for col, (task, title) in enumerate([('throughput', 'Downlink throughput'),
                                             ('prb', 'Downlink PRB utilization')]):
            data = result['tasks'][task]
            for row, metric in enumerate(('nmae', 'cell_p90_nmae')):
                ax = axes[row, col]
                base = data['baseline'][metric]
                baseline = error_line(ax, centers, np.full(len(centers), base), MINT, 's',
                                      'Ridge / target only', reference=True)
                if row == col == 0:
                    legend.append(baseline)
                for index, (policy, color, marker, name) in enumerate(policies):
                    points = sorted((v for v in data['phase_mean_metrics'] if v['policy'] == policy),
                                    key=lambda v: v['budget'])
                    if [v['budget'] for v in points] != budgets:
                        raise ValueError(f"Missing budget in {task}, {policy}")
                    raw = np.array([v[metric] for v in points])
                    delta = raw - base
                    # A small offset keeps near-ties at the largest budget visible.
                    x = centers + (index - 1) * .05
                    error_gap(ax, x, raw, base, color)
                    line = error_line(ax, x, raw, color, marker, 'Ridge / ' + name.lower())
                    if row == col == 0:
                        legend.append(line)
                    edge = '#a58b13' if policy == 'round_robin' else color
                    record = dict(target=task, metric=metric, policy=policy, budgets=budgets,
                                  raw_values=raw.tolist(), baseline=base, values=delta.tolist())
                    if row == 0:
                        ci = np.array([v['difference95_block48'] for v in points])
                        if np.any(ci[:, 0] > delta) or np.any(ci[:, 1] < delta):
                            raise ValueError(f"Paired interval excludes its estimate for {task}, {policy}")
                        # The distance from the reference to each whisker is the saved paired contrast.
                        ax.errorbar(x, raw, yerr=np.vstack((delta-ci[:, 0], ci[:, 1]-delta)),
                                    fmt='none', ecolor=edge, elinewidth=.7, capsize=1.8,
                                    capthick=.7, zorder=3)
                        record['paired_difference95_block48'] = ci.tolist()
                    records.append(record)
                area_style(ax)
                ax.set(xlim=(-.37, centers[-1] + .37), xticks=centers, xticklabels=budgets)
                ax.margins(y=.17)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.tick_params(labelbottom=row == 1)
                if row == 1:
                    ax.set_xlabel('Budget (reads per cell-hour)', fontsize=8)
                if col == 0:
                    ax.set_ylabel(('Mean nMAE', 'Cell P90 nMAE')[row], fontsize=8,
                                  color=AREA_RED if row == 0 else AREA_BLUE)
                label = f"({chr(97 + 2*row + col)})"
                ax.set_title(f"{label}  {title}" if row == 0 else label,
                             loc='left', fontsize=8.2, pad=2)

        fig.legend(handles=legend, ncol=2, loc='upper center', bbox_to_anchor=(.535, .995),
                   fontsize=7.2, frameon=True, edgecolor='#d6d6d6', columnspacing=1.05,
                   handlelength=1.7, borderpad=.32)
        export(fig, project_path('paper_figures_tables'), 'figure_4_policy_comparison')
        project_path('paper_figures_tables/figure_4_budget_source_data.json').write_text(
            json.dumps({'source': 'acquisition_development_budget_sweep.json',
                        'budget_records': records,
                        'display': 'Solid lines show policies, with overlapping half-transparent ribbons to the shared target-only Ridge reference (cyan dash-dot, open squares). Upper whiskers show saved 48-hour paired difference intervals shifted by the reference. Lower panels are descriptive. Budget categories are equally spaced, with policy series slightly offset within each category.',
                        'new_test_runs': 0}, indent=2) + '\n', encoding='utf-8')
    if not budget_only:
        draw_forecast_traces(result, project_path('paper_figures_tables'))


def draw_forecast_traces(result, output):
    # Marker placement distinguishes curves that coincide. Every hourly value
    # is plotted at its recorded timestamp, irrespective of the target-read phase.
    styles = (
        ('fixed', 'Fixed', MINT, 's', '-', 1),
        ('round_robin', 'Rotating', YELLOW, '^', '--', 3),
        ('adaptive', 'Age/change', AREA_RED, 'o', ':', 5),
        ('target_only', 'Target only', CYAN, 's', '-.', 7),
    )
    tasks = (('throughput', 'Throughput (Mbps)'), ('prb', 'PRB utilization (%)'))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.3, 3.82), sharex=True)
        fig.subplots_adjust(left=.091, right=.986, bottom=.126, top=.855, wspace=.29, hspace=.32)
        for row, (task, ylabel) in enumerate(tasks):
            data = result['tasks'][task]
            trace = data['trace']
            truth = np.asarray(trace['truth'])
            hours = np.arange(len(truth))
            axes[row, 0].plot(hours, truth, color='#222222', linewidth=1.35,
                              label='Recorded target', zorder=5)
            for key, label, color, marker, linestyle, offset in styles:
                forecast = np.asarray(trace['predictions'][key])
                error = np.abs(forecast - truth) / data['target_scale']
                for ax, series in zip(axes[row], (forecast, error)):
                    ax.plot(hours, series, label=label, color=color, linestyle=linestyle,
                            marker=marker, markevery=(offset, 8), markersize=2.9,
                            markerfacecolor='white' if key == 'target_only' else color,
                            markeredgecolor='#a58b13' if key == 'round_robin' else color,
                            markeredgewidth=.65, linewidth=1.0, zorder=3)
            for col, ax in enumerate(axes[row]):
                area_style(ax)
                ax.grid(linewidth=.5, alpha=.55)
                ax.set(xlim=(-.4, 47.4), xticks=[0, 12, 24, 36, 47],
                       ylabel=ylabel if col == 0 else 'Absolute normalized error')
                title = 'One-hour-ahead forecasts' if col == 0 else 'Forecast errors'
                ax.set_title(f'({chr(97 + 2*row + col)})  {title}', loc='left', fontsize=8.2, pad=2)
                if col == 1:
                    ax.set_ylim(bottom=0)
                if row == 1:
                    ax.set_xlabel('Target time (hours from window start)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc='upper center', bbox_to_anchor=(.535, .995),
                   fontsize=7.2, frameon=True, edgecolor='#d6d6d6', columnspacing=1.05,
                   handlelength=2.3, borderpad=.32)
        export(fig, output, 'figure_5_forecast_traces')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--budget-only',action='store_true',help='Update Figure 4 only')
    scope.add_argument('--traces-only',action='store_true',help='Update Figure 5 only')
    args = parser.parse_args()
    main(budget_only=args.budget_only, traces_only=args.traces_only)
