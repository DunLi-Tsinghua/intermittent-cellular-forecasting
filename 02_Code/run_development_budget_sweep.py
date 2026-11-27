"""Additional development-only budget sensitivity; never opens held-out counter values."""

from project_paths import project_path, DATA_PATH
import json
import hashlib
from pathlib import Path
import numpy as np
from run_low_budget import TARGET, WARMUP, calibrate, features, load_panel, replay, paired_interval
from run_acquisition_robust_ridge import prepare_ridge, predict_ridge, support, scheduled_target_only

ROOT = Path(__file__).resolve().parents[1]
DATA = DATA_PATH
BUDGETS = (2, 4, 8, 12, 24)
POLICIES = ('fixed', 'round_robin', 'adaptive')

def metric(e):
    return {'nmae':float(e.mean()), 'cell_p90_nmae':float(np.quantile(e.mean(axis=0), .9))}

def main():
    frozen = project_path('acquisition_final_holdout.json')
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest() if frozen.exists() else None
    output = {'protocol': {'development_hours':1890, 'fit_hours':1260, 'ridge_alpha':1,
        'budgets':BUDGETS, 'phases':[0,1,2,3], 'policies':POLICIES,
        'purpose':'Post-lock exploratory sensitivity on development data only; no retuning of final method.',
        'trace_selection':'Phase 0; cell with median training-period target standard deviation; earliest 48 consecutive valid target times.',
        'final_result_sha256':digest}, 'tasks':{}}
    arrays = {}
    for task, name in [('throughput',TARGET), ('prb','LTE_DL PRB Utilizing Rate(%)')]:
        raw,times,target,dev_end,_ = load_panel(DATA, development_only=True,target_name=name)
        assert len(raw)==1890
        ticks=np.arange(dev_end)
        reset=np.r_[True,np.diff(times)!=np.timedelta64(1,'h')]
        elapsed=ticks-np.maximum.accumulate(np.where(reset,ticks,0))
        panel,relevance,order,scale=calibrate(raw,reset,target,1260)
        origins=ticks[:-1][(elapsed[:-1]>=WARMUP+3)&~reset[1:]]
        train=origins[origins+1<1260]; valid=origins[origins>=1260]
        clock=times[valid].astype('datetime64[h]').astype(np.int64)
        truth=panel[valid+1,:,target]; y=panel[train+1,:,target].ravel()
        cell=int(np.argsort(raw[:1260,:,target].std(axis=0),kind='stable')[raw.shape[1]//2])
        trace_indices=np.arange(48)
        assert np.all(np.diff(times[valid[trace_indices]+1])==np.timedelta64(1,'h'))
        center=float(raw[:1260,:,target].mean())
        trace={'phase':0,'cell_index':cell,'selection_training_target_std':float(raw[:1260,cell,target].std()),
               'target_times':[str(v) for v in times[valid[:48]+1]],
               'truth':raw[valid[:48]+1,cell,target].tolist(),'predictions':{}}
        errors={}; rows=[]; baselines=[]; target_masks={}
        for phase in range(4):
            held,age,observed=scheduled_target_only(panel,target,elapsed,phase)
            pred,_=predict_ridge(prepare_ridge(features(held,age,observed,0,train),features(held,age,observed,0,valid),y,support(observed,0,train)),1)
            pred=pred.reshape(truth.shape); errors[phase,0,'target_only']=np.abs(pred-truth)
            target_masks[phase]=observed[:,:,0].copy()
            baselines.append({'phase':phase,**metric(errors[phase,0,'target_only']),
                'evaluation_replay_reads':int(observed[1260:].sum()),'mean_reads_per_cell_hour':float(observed[1260:].mean())})
            if phase==0: trace['predictions']['target_only']=(pred[:48,cell]*scale+center).tolist()
            for budget in BUDGETS:
                for policy in POLICIES:
                    held,age,observed=replay(panel,elapsed,target,4,budget,policy,order,relevance,phase=phase)
                    assert np.array_equal(observed[:,:,target],target_masks[phase])
                    assert np.all(observed.sum(axis=2)==budget)
                    prepared=prepare_ridge(features(held,age,observed,target,train),features(held,age,observed,target,valid),y,support(observed,target,train))
                    pred,_=predict_ridge(prepared,1); pred=pred.reshape(truth.shape)
                    error=np.abs(pred-truth); assert np.isfinite(error).all()
                    errors[phase,budget,policy]=error
                    arrays[f'{task}_p{phase}_b{budget}_{policy}']=error.astype(np.float32)
                    rows.append({'phase':phase,'budget':budget,'policy':policy,**metric(error),
                        'evaluation_replay_reads':int(observed[1260:].sum()),
                        'scored_origin_reads':int(observed[valid].sum()),
                        'evaluation_target_reads':int(observed[1260:,:,target].sum()),
                        'retained_features':int(prepared[-1].sum())})
                    if phase==0 and budget==4: trace['predictions'][policy]=(pred[:48,cell]*scale+center).tolist()
                print(f'{task} phase={phase} budget={budget} complete',flush=True)
            arrays[f'{task}_p{phase}_target_only']=errors[phase,0,'target_only'].astype(np.float32)
        baseline=np.mean([errors[p,0,'target_only'] for p in range(4)],axis=0)
        means=[]
        for budget in BUDGETS:
            for policy in POLICIES:
                error=np.mean([errors[p,budget,policy] for p in range(4)],axis=0)
                means.append({'budget':budget,'policy':policy,**metric(error),
                    'mean95_block48':paired_interval(error,clock,48),
                    'difference95_block48':paired_interval(error-baseline,clock,48),
                    'relative_nmae_change_percent':float(100*(error.mean()/baseline.mean()-1))})
        output['tasks'][task]={'target':name,'target_scale':float(scale),'evaluation_origins':len(valid),
            'windows_per_phase':int(truth.size),'baseline_rows':baselines,'baseline':metric(baseline),
            'rows':rows,'phase_mean_metrics':means,'trace':trace}
        arrays[f'{task}_target_times']=times[valid+1].astype('datetime64[h]').astype(np.int64)
    if digest is not None:
        assert hashlib.sha256(frozen.read_bytes()).hexdigest()==digest
    np.savez_compressed(project_path('acquisition_development_budget_sweep.npz'),**arrays)
    (project_path('acquisition_development_budget_sweep.json')).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')

if __name__=='__main__': main()
