"""Official recent models on exactly the supported Ridge features, development only."""

from project_paths import project_path, DATA_PATH
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project_path('local_runtime/site')))
import argparse,copy,hashlib,json,time,subprocess
from types import SimpleNamespace
import numpy as np
import torch
from run_low_budget import TARGET,load_panel,calibrate,replay,features,paired_interval
from run_acquisition_robust_ridge import support,prepare_ridge,predict_ridge,scheduled_target_only

def feature_coordinates(target,channels):
    result=[(24-lag,('held',target)) for lag in range(25)]
    result.extend((24-lag,('held',j)) for lag in (0,1,6,24) for j in range(channels) if j!=target)
    result.extend((24,(kind,j)) for kind in ('age','unseen','read') for j in range(channels))
    assert len(result)==25+4*(channels-1)+3*channels and len(set(result))==len(result)
    return result

def tensorize(z,keep,target,channels):
    coords=[v for v,k in zip(feature_coordinates(target,channels),keep) if k]
    groups=list(dict.fromkeys(g for _,g in coords)); lookup={g:i for i,g in enumerate(groups)}
    rows=np.array([t for t,_ in coords]);cols=np.array([lookup[g] for _,g in coords])
    out=np.zeros((len(z),25,len(groups)),dtype=np.float32);out[:,rows,cols]=z
    assert np.allclose(out[:,rows,cols],z,atol=5e-7)
    return out,lookup['held',target],{'retained_columns':int(keep.sum()),'channels':len(groups),
             'coordinates':[[int(t),int(c)] for t,c in zip(rows,cols)],'groups':[list(g) for g in groups]}

def split(raw,times,target,fit_end,end,phase,policy='fixed'):
    raw=raw[:end];clock=times[:end];ticks=np.arange(end)
    reset=np.r_[True,np.diff(clock)!=np.timedelta64(1,'h')]
    elapsed=ticks-np.maximum.accumulate(np.where(reset,ticks,0))
    panel,relevance,rank,scale=calibrate(raw,reset,target,fit_end)
    if policy=='fixed':
        held,age,mask=replay(panel,elapsed,target,4,4,'fixed',rank,relevance,phase=phase)
        feature_target=target
    else:
        held,age,mask=scheduled_target_only(panel,target,elapsed,phase);feature_target=0
    origins=ticks[:-1][(elapsed[:-1]>=27)&~reset[1:]]
    train=origins[origins+1<fit_end];valid=origins[origins>=fit_end]
    train_x=features(held,age,mask,feature_target,train);valid_x=features(held,age,mask,feature_target,valid)
    y=panel[train+1,:,target].ravel();truth=panel[valid+1,:,target]
    cov=support(mask,feature_target,train)
    prepared=prepare_ridge(train_x,valid_x,y,cov)
    fit_z=prepare_ridge(train_x,train_x,y,cov)[2]
    train_tensor,target_slot,mapping=tensorize(fit_z,prepared[-1],feature_target,held.shape[2])
    valid_tensor,slot2,mapping2=tensorize(prepared[2],prepared[-1],feature_target,held.shape[2])
    assert target_slot==slot2 and mapping==mapping2
    pred,_=predict_ridge(prepared,1)
    return dict(train=train_tensor,valid=valid_tensor,y=y.astype(np.float32),truth=truth.astype(np.float32),
        target_slot=target_slot,mapping=mapping,ridge_error=np.abs(pred.reshape(truth.shape)-truth),
        persistence_error=np.abs(held[valid,:,feature_target]-truth),clock=clock[valid].astype('datetime64[h]').astype(np.int64),
        evaluation_reads=int(mask[fit_end:].sum()),scored_reads=int(mask[valid].sum()),
        target_reads=int(mask[fit_end:,:,feature_target].sum()),target_scale=float(scale))

def model_config(channels):
    return SimpleNamespace(seq_len=25,pred_len=1,label_len=0,task_name='short_term_forecast',
        d_model=64,d_core=32,d_ff=128,e_layers=2,dropout=.1,activation='gelu',use_norm=0,
        enc_in=channels,c_out=channels,down_sampling_layers=1,down_sampling_window=2,
        down_sampling_method='avg',channel_independence=0,decomp_method='moving_avg',
        moving_avg=3,embed='timeF',freq='h',use_future_temporal_feature=0,top_k=3)

def train_model(Model,part,seed,max_epochs,select):
    torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
    net=Model(model_config(part['train'].shape[-1])).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    x=torch.as_tensor(part['train'],device='cuda');y=torch.as_tensor(part['y'],device='cuda')
    vx=torch.as_tensor(part['valid'],device='cuda');vy=torch.as_tensor(part['truth'].ravel(),device='cuda')
    best=float('inf');best_epoch=0;wait=0;history=[];start=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        net.train();indices=torch.randperm(len(x),device='cuda')
        for batch in indices.split(1024):
            opt.zero_grad(set_to_none=True)
            pred=net(x[batch],None,None,None)[:,0,part['target_slot']]
            loss=torch.mean((pred-y[batch])**2)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        if select:
            net.eval()
            with torch.no_grad():
                predictions=torch.cat([net(b,None,None,None)[:,0,part['target_slot']] for b in vx.split(2048)])
                val=float(torch.mean((predictions-vy)**2))
            history.append(val)
            if val<best:best=val;best_epoch=epoch;wait=0
            else:wait+=1
            if wait>=5:break
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    if select:
        del net,opt,x,y,vx,vy;torch.cuda.empty_cache()
        return {'selected_epochs':best_epoch,'inner_mse':best,'inner_history':history,'selection_seconds':elapsed}
    net.eval();torch.cuda.synchronize();start=time.perf_counter()
    with torch.no_grad():
        pred=torch.cat([net(b,None,None,None)[:,0,part['target_slot']] for b in vx.split(2048)]).cpu().numpy()
    torch.cuda.synchronize();inference=time.perf_counter()-start
    count=sum(p.numel() for p in net.parameters())
    del net,opt,x,y,vx,vy;torch.cuda.empty_cache()
    return pred.reshape(part['truth'].shape),{'fit_seconds':elapsed,'prediction_seconds':inference,'parameters':count}

def metric(e):return {'nmae':float(e.mean()),'cell_p90_nmae':float(np.quantile(e.mean(axis=0),.9))}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',choices=['SOFTS','TimeMixer'],required=True)
    parser.add_argument('--policy',choices=['fixed','target_only'],default='fixed')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    vendor=project_path('vendor')/args.model;sys.path.insert(0,str(vendor))
    if args.model=='SOFTS':from models.SOFTS import Model
    else:from models.TimeMixer import Model
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    final_path = project_path('acquisition_final_holdout.json')
    frozen = hashlib.sha256(final_path.read_bytes()).hexdigest() if final_path.exists() else None
    tag=args.model if args.policy=='fixed' else args.model+'_target_only'
    result={'model':args.model,'policy':args.policy,'purpose':'post-lock development-only matched-feature comparator',
        'protocol':'recent_forecaster_protocol.md','seed_ids':[0,1,2],
        'vendor_commit':subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip(),
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'final_result_sha256':frozen,'tasks':{}}
    arrays={}
    for key,target_name in [('throughput',TARGET),('prb','LTE_DL PRB Utilizing Rate(%)')]:
        raw,times,target,_,_=load_panel(DATA_PATH,development_only=True,target_name=target_name)
        rows=[];neural_errors={};ridge_errors=[];persist_errors=[]
        for phase in range(4):
            inner=split(raw,times,target,1008,1260,phase,args.policy);outer=split(raw,times,target,1260,1890,phase,args.policy)
            assert len(inner['truth'])==251 and len(outer['truth'])==601
            ridge_errors.append(outer['ridge_error']);persist_errors.append(outer['persistence_error'])
            for seed in range(1 if args.smoke else 3):
                chosen=train_model(Model,inner,seed,2 if args.smoke else 30,True)
                pred,timing=train_model(Model,outer,seed,chosen['selected_epochs'],False)
                error=np.abs(pred-outer['truth']);neural_errors[phase,seed]=error
                arrays[f'{key}_phase{phase}_seed{seed}']=error
                rows.append({'phase':phase,'seed':seed,**metric(error),**chosen,**timing,
                    'ridge':metric(outer['ridge_error']),'persistence':metric(outer['persistence_error']),
                    'evaluation_reads':outer['evaluation_reads'],'scored_reads':outer['scored_reads'],
                    'target_reads':outer['target_reads'],'inner_mapping':inner['mapping'],'outer_mapping':outer['mapping']})
                print(f'{tag} {key} phase={phase} seed={seed} epochs={chosen["selected_epochs"]} nMAE={error.mean():.6f} fit={timing["fit_seconds"]:.1f}s',flush=True)
                if args.smoke:
                    (project_path(f'recent_forecaster_{tag}_smoke.json')).write_text(json.dumps(rows[-1],indent=2)+'\n')
                    return
        ridge=np.mean(ridge_errors,axis=0);persistence=np.mean(persist_errors,axis=0)
        neural=np.mean(list(neural_errors.values()),axis=0);delta=neural-ridge
        seedmeans=[float(np.mean([neural_errors[p,s] for p in range(4)])) for s in range(3)]
        result['tasks'][key]={'target':target_name,'rows':rows,'mean_seed_error':metric(neural),
            'ridge':metric(ridge),'persistence':metric(persistence),'seed_nmae':seedmeans,
            'seed_nmae_sd':float(np.std(seedmeans,ddof=1)),
            'difference':{'delta_nmae':float(delta.mean()),'block95':{str(b):paired_interval(delta,outer['clock'],b) for b in (24,48)}},
            'phase_means':[{'phase':p,**metric(np.mean([neural_errors[p,s] for s in range(3)],axis=0)),
                           'ridge':metric(ridge_errors[p]),'persistence':metric(persist_errors[p])} for p in range(4)]}
        path=project_path(f'recent_forecaster_{tag}.json');path.write_text(json.dumps(result,indent=2)+'\n')
    if frozen is not None:
        assert hashlib.sha256(final_path.read_bytes()).hexdigest()==frozen
    np.savez_compressed(project_path(f'recent_forecaster_{tag}_errors.npz'),**arrays)

if __name__=='__main__':main()
