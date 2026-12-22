"""Daily complete-universe forward passes, one shared model and one update per date."""
import argparse
import json
from pathlib import Path
import time
from common import np,pd,sha,write,load_config,verify_sources,rankic
from prepare import verify_data
from data import DailyPanels
from network import CrossSectionalTransformer,ranking_loss
import torch


def architecture(cfg):
    return dict(factor_count=len(cfg['factor_ids']),embedding=cfg['embedding'],layers=cfg['layers'],heads=cfg['heads'],dropout=cfg['dropout'])


def save(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def validate(model,data,cfg,out,epoch):
    model.eval();values=[];rows=data.meta['splits']['validation']
    with torch.inference_mode():
        for step,day in enumerate(rows,1):
            batch=data.get(day)
            prediction=model(batch['panel']).numpy()
            value=rankic(prediction,batch['target'].numpy())
            if value is not None:values.append(value)
            if step%20==0:write(out/'progress.json',dict(state='validating',epoch=epoch,dates_done=step,dates_total=len(rows)))
    if not values:raise ValueError('no valid validation RankIC')
    return float(np.mean(values))


def fit(run,seed):
    run=Path(run);cfg=load_config(run);verify_sources(run);verify_data(run)
    out=run/'training'/str(seed);out.mkdir(parents=True,exist_ok=True);signature=sha(run/'config.json')
    if (out/'complete.json').exists():
        done=json.loads((out/'complete.json').read_text())
        if done['config_sha256']!=signature or sha(out/'best.pt')!=done['checkpoint_sha256']:raise ValueError('completed fit changed')
        return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed);data=DailyPanels(run)
    model=CrossSectionalTransformer(**architecture(cfg))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    rows=[];best=-float('inf');stagnant=0
    if (out/'last.pt').exists():
        old=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if old['config_sha256']!=signature:raise ValueError('resume config mismatch')
        model.load_state_dict(old['model']);optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['torch_rng']);rng.bit_generator.state=old['numpy_rng']
        rows,best,stagnant=old['rows'],old['best'],old['stagnant']
    for epoch in range(len(rows)+1,cfg['max_epochs']+1):
        if stagnant>=cfg['patience']:break
        started=time.monotonic();model.train();losses=[];days=rng.permutation(data.meta['splits']['train'])
        for step,day in enumerate(days,1):
            batch=data.get(day)
            # Every token in the same-day context participates in this forward pass.
            optimizer.zero_grad(set_to_none=True)
            prediction=model(batch['panel'])
            loss=ranking_loss(prediction,batch['target'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            losses.append(float(loss.detach()))
            if step%10==0:write(out/'progress.json',dict(state='training',seed=seed,epoch=epoch,dates_done=step,dates_total=len(days),
                 mean_train_loss=float(np.mean(losses)),last_context_stocks=len(batch['nodes']),seconds=round(time.monotonic()-started,2)))
        score=validate(model,data,cfg,out,epoch)
        row=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_rankic=score,seconds=round(time.monotonic()-started,2));rows.append(row)
        if score>best+cfg['min_delta']:
            best,stagnant=score,0
            save(out/'best.pt',dict(state_dict=model.state_dict(),config_sha256=signature,epoch=epoch,seed=seed,validation_rankic=score,architecture=architecture(cfg)))
        else:stagnant+=1
        save(out/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,
            config_sha256=signature,rows=rows,best=best,stagnant=stagnant))
        pd.DataFrame(rows).to_csv(out/'training_log.csv',index=False);write(out/'progress.json',dict(state='epoch_complete',seed=seed,**row))
        print(json.dumps(dict(seed=seed,**row)),flush=True)
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    write(out/'complete.json',dict(state='complete',seed=seed,config_sha256=signature,checkpoint_sha256=sha(out/'best.pt'),best_epoch=checkpoint['epoch'],
        best_validation_rankic=checkpoint['validation_rankic'],epochs=len(rows),hit_epoch_cap=len(rows)==cfg['max_epochs'],
        train_dates=len(data.meta['splits']['train']),validation_dates=len(data.meta['splits']['validation']),
        parameters=sum(p.numel() for p in model.parameters()),seconds=sum(r['seconds'] for r in rows)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--seed',type=int,required=True);a=parser.parse_args();fit(a.run,a.seed)
