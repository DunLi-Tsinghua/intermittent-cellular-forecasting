"""Aggregate saved development results; no model training or new test access."""

from project_paths import project_path, DATA_PATH
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from run_low_budget import paired_interval
from run_acquisition_state_budget import p90_difference
from result_plot_style import BLUE,ORANGE,RED,style_axis,save

ROOT=Path(__file__).resolve().parents[1];OUT=project_path('paper_figures_tables')

def metric(e):return {'nmae':float(e.mean()),'cell_p90_nmae':float(np.quantile(e.mean(axis=0),.9))}

def write_comparison_tables(summary, records):
    lines = [
        r'\begin{table}[htbp]\centering\footnotesize',
        r'\caption{Development forecast errors under two acquisition policies.}\label{tab:recent_forecasters}',
        r'\setlength{\tabcolsep}{2pt}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule',
        r'& \multicolumn{2}{c}{Mean nMAE} & \multicolumn{2}{c}{Cell P90} & \multicolumn{2}{c}{Mean nMAE difference} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}',
        r'Predictor & Target & Fixed 4 & Target & Fixed 4 & $\Delta$ & 95\% CI \\\midrule',
    ]
    for task, title in (('throughput', 'Downlink throughput'), ('prb', 'Downlink PRB utilization')):
        if task == 'prb':
            lines.append(r'\addlinespace')
        lines.append(r'\multicolumn{7}{@{}l}{\textit{' + title + r'}} \\')
        task_result = summary['tasks'][task]
        persistence = task_result['persistence']
        lines.append(f"Persistence & {persistence['nmae']:.4f} & -- & "
                     f"{persistence['cell_p90_nmae']:.4f} & -- & -- & -- " + r'\\')
        for model in ('Ridge', 'SOFTS', 'TimeMixer'):
            result = task_result['heads'][model]
            target, fixed = result['target_only'], result['fixed']
            lo, hi = result['difference']['block95']['48']
            delta = result['difference']['delta_nmae']
            lines.append(f"{model} & {target['nmae']:.4f} & {fixed['nmae']:.4f} & "
                         f"{target['cell_p90_nmae']:.4f} & {fixed['cell_p90_nmae']:.4f} & "
                         f"${delta:.5f}$ & $[{lo:.5f}, {hi:.5f}]$ " + r'\\')
    lines += [
        r'\bottomrule\end{tabular*}\par\smallskip\footnotesize',
        r'Target reads only the target, every four hours. Fixed 4 reads four counters per cell-hour on the same target schedule. '
        r'$\Delta$ is fixed 4 minus target only, with paired 48-hour moving-block intervals. '
        r'Each phase covers 601 origins and 33 cells. For neural heads, errors are averaged across three seeds '
        r'and four phases before computing cell P90. Intervals condition on the fitted models.',
        r'\end{table}',
    ]
    (OUT / 'table_5_recent_forecasters.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    details = [
        r'\begin{table}[htbp]\centering\small',
        r'\caption{Training epochs, parameter counts and seed variability.}\label{tab:recent_training_details}',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule',
        r'& & & \multicolumn{2}{c}{Throughput} & \multicolumn{2}{c}{PRB utilization} \\',
        r'\cmidrule(lr){4-5}\cmidrule(l){6-7}',
        r'Predictor & Policy & Parameters & Epochs & SD & Epochs & SD \\\midrule',
    ]
    for model in ('SOFTS', 'TimeMixer'):
        for policy, label in (('target_only', 'Target only'), ('fixed', 'Fixed 4')):
            tasks = records[model, policy]['tasks']
            counts = {fit['parameters'] for result in tasks.values() for fit in result['rows']}
            count = f'{min(counts):,}' if len(counts) == 1 else f'{min(counts):,}--{max(counts):,}'
            row = [model, label, count]
            for task in ('throughput', 'prb'):
                result = tasks[task]
                epochs = [fit['selected_epochs'] for fit in result['rows']]
                row.extend([f'{min(epochs)}--{max(epochs)}', f"{result['seed_nmae_sd']:.5f}"])
            details.append(' & '.join(row) + r' \\')
    details += [
        r'\bottomrule\end{tabular*}\par\smallskip\footnotesize',
        r'Epoch ranges span all phases and seeds. SD is the standard deviation across three seeds of the four-phase mean nMAE.',
        r'\end{table}',
    ]
    (OUT / 'table_recent_training_details.tex').write_text('\n'.join(details) + '\n', encoding='utf-8')


def main():
    old=np.load(project_path('acquisition_development_budget_sweep.npz'))
    count_rows=json.loads((project_path('acquisition_development_phases.json')).read_text())['results']
    count_reference={r['phase']:r for r in count_rows if r['budget']==4 and r['policy']=='fixed'}
    records={};arrays={}
    for model in ('SOFTS','TimeMixer'):
        for policy in ('fixed','target_only'):
            tag=model if policy=='fixed' else model+'_target_only'
            r=json.loads((project_path(f'recent_forecaster_{tag}.json')).read_text())
            assert set(r['tasks'])=={'throughput','prb'}
            records[model,policy]=r;arrays[model,policy]=np.load(project_path(f'recent_forecaster_{tag}_errors.npz'))
    summary={'purpose':'Exploratory development comparison, no final-period rerun',
             'interval_scope':'Conditional on the three fitted neural seeds; shared-hour resampling retains cells, phases, policies and seeds',
             'tasks':{}}
    for task in ('throughput','prb'):
        clock=old[f'{task}_target_times']-1
        ridge={'fixed':np.stack([old[f'{task}_p{p}_b4_fixed'] for p in range(4)]),
               'target_only':np.stack([old[f'{task}_p{p}_target_only'] for p in range(4)])}
        heads={};phase_errors={'Ridge':ridge}
        for model in ('SOFTS','TimeMixer'):
            phase_errors[model]={policy:np.stack([np.mean([arrays[model,policy][f'{task}_phase{p}_seed{s}'] for s in range(3)],axis=0)
                                                  for p in range(4)]) for policy in ('fixed','target_only')}
        for model in ('Ridge','SOFTS','TimeMixer'):
            pooled={p:phase_errors[model][p].mean(axis=0) for p in ('fixed','target_only')}
            diff=pooled['fixed']-pooled['target_only']
            heads[model]={'fixed':metric(pooled['fixed']),'target_only':metric(pooled['target_only']),
                'difference':{'delta_nmae':float(diff.mean()),'block95':{str(b):paired_interval(diff,clock,b) for b in (24,48)}},
                'p90_difference':p90_difference(pooled['target_only'].astype(np.float64),pooled['fixed'].astype(np.float64),clock),
                'relative_change_percent':float(100*(pooled['fixed'].mean()/pooled['target_only'].mean()-1)),
                'cells_with_higher_error':int(np.sum(diff.mean(axis=0)>0)),
                'cell_mean_changes':diff.mean(axis=0).astype(float).tolist(),
                'phase_mean_changes':[float(phase_errors[model]['fixed'][p].mean()-phase_errors[model]['target_only'][p].mean()) for p in range(4)],
                'phase_p90_changes':[metric(phase_errors[model]['fixed'][p])['cell_p90_nmae']-metric(phase_errors[model]['target_only'][p])['cell_p90_nmae'] for p in range(4)],
                'phase_metrics':{p:[metric(e) for e in phase_errors[model][p]] for p in ('fixed','target_only')}}
            if model!='Ridge':
                heads[model]['seed_nmae_sd']={p:records[model,p]['tasks'][task]['seed_nmae_sd'] for p in ('fixed','target_only')}
                heads[model]['per_seed_paired_change']=[float(np.mean([
                    arrays[model,'fixed'][f'{task}_phase{p}_seed{s}']-arrays[model,'target_only'][f'{task}_phase{p}_seed{s}']
                    for p in range(4)])) for s in range(3)]
                ridge_diff=ridge['fixed'].mean(axis=0)-ridge['target_only'].mean(axis=0)
                did=diff-ridge_diff
                heads[model]['gain_difference_from_ridge']={'estimate':float(did.mean()),'block95':{str(b):paired_interval(did,clock,b) for b in (24,48)}}
        persist=records['SOFTS','fixed']['tasks'][task]['persistence']
        # Independent acquisition implementations must give the same deterministic Ridge and persistence scores.
        for model in ('SOFTS','TimeMixer'):
            for policy in ('fixed','target_only'):
                r=records[model,policy]['tasks'][task]
                assert np.isclose(r['ridge']['nmae'],heads['Ridge'][policy]['nmae'],atol=2e-7)
                assert np.isclose(r['persistence']['nmae'],persist['nmae'],atol=2e-7)
                for row in r['rows']:
                    ref=count_reference[row['phase']]
                    assert row['target_reads']==ref['evaluation_target_reads']
                    assert row['scored_reads']==(601*33*4 if policy=='fixed' else ref['scored_target_reads'])
                    assert row['evaluation_reads']==(630*33*4 if policy=='fixed' else ref['evaluation_target_reads'])
        summary['tasks'][task]={'heads':heads,'persistence':persist}
    (project_path('recent_forecaster_comparison.json')).write_text(json.dumps(summary,indent=2)+'\n')

    write_comparison_tables(summary, records)

    styles=[('Ridge',BLUE,'s'),('SOFTS',ORANGE,'o'),('TimeMixer',RED,'^')]
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42}):
        fig,axes=plt.subplots(2,2,figsize=(7.4,4.0));fig.subplots_adjust(left=.10,right=.985,bottom=.12,top=.84,wspace=.32,hspace=.48)
        handles=[Line2D([],[],color=c,marker=m,lw=.85,ms=2.6,label=n) for n,c,m in styles]
        handles += [Line2D([],[],color='#555555',ls=':',marker='s',mfc='white',lw=.85,ms=2.6,label='Target only'),
                    Line2D([],[],color='#555555',ls='-',marker='s',lw=.85,ms=2.6,label='Fixed 4')]
        fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.54,.995),fontsize=7.2,frameon=True,edgecolor='#cccccc',columnspacing=.95,handlelength=1.8)
        for i,(task,title) in enumerate([('throughput','Throughput'),('prb','PRB utilization')]):
            heads=summary['tasks'][task]['heads']
            for y,(model,color,marker) in enumerate(styles):
                for policy,line,fill in [('target_only',':','white'),('fixed','-',color)]:
                    axes[i,0].plot(range(4),[m['nmae'] for m in heads[model]['phase_metrics'][policy]],
                        color=color,marker=marker,ls=line,mfc=fill,ms=2.6,lw=.85,mew=.65)
                r=heads[model]['difference'];point=r['delta_nmae']
                for block,off,fill in [('24',-.10,'white'),('48',.10,color)]:
                    lo,hi=r['block95'][block]
                    axes[i,1].errorbar(point,y+off,xerr=[[point-lo],[hi-point]],color=color,fmt=marker,
                        mfc=fill,ms=3,mew=.65,elinewidth=.75,capsize=1.8)
            axes[i,0].set(title=f'({chr(97+i*2)}) {title}',xlabel='Target-sampling phase',ylabel='Mean nMAE',xticks=[0,1,2,3],xlim=(-.12,3.12))
            axes[i,1].axvline(0,color='#555555',ls=':',lw=.65)
            axes[i,1].set(title=f'({chr(98+i*2)}) Auxiliary-read effect',xlabel='Fixed 4 minus target only',yticks=[0,1,2],yticklabels=['Ridge','SOFTS','TimeMixer'],ylim=(2.5,-.5))
            axes[i,1].text(.98,.04,'Open: 24 h · filled: 48 h',transform=axes[i,1].transAxes,ha='right',fontsize=6.5)
            for ax in axes[i]:style_axis(ax)
        save(fig,'figure_6_recent_forecasters')

if __name__=='__main__':main()
