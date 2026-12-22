"""Three fixed seeds, one frozen chronological split, one alpha target."""
import argparse
import json
from pathlib import Path
import random
import time

from common import np, pd, sha, write, load_config, verify_sources, sequence, rankic
from network import TemporalEncoder, ranking_loss
from prepare import verify_data
import torch


def architecture(cfg):
    return dict(factor_count=len(cfg['factor_ids']),lookback=cfg['lookback'],
                embedding=cfg['embedding'],layers=cfg['layers'],heads=cfg['heads'],dropout=cfg['dropout'])


def predict(model, x, chunk=256):
    return torch.cat([model(x[j:j+chunk]) for j in range(0,len(x),chunk)])


def validate(model,features,weekly,labels,rows,cfg):
    model.eval();observed=[]
    with torch.inference_mode():
        for k in rows:
            nodes=np.flatnonzero(np.isfinite(labels[k]))
            x=torch.from_numpy(sequence(features,int(weekly[k]),nodes,cfg['lookback']))
            p=predict(model,x,cfg['chunk_size']).numpy()
            value=rankic(p,labels[k,nodes])
            if value is not None:observed.append(value)
    if not observed:raise ValueError('no finite validation RankIC')
    return float(np.mean(observed))


def checkpoint(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def fit(run,seed):
    run=Path(run);cfg=load_config(run)
    verify_sources(run);verify_data(run)
    out=run/'training'/str(seed);out.mkdir(parents=True,exist_ok=True)
    cfg_sha=sha(run/'config.json')
    if (out/'complete.json').exists():
        done=json.loads((out/'complete.json').read_text())
        if done['config_sha256']!=cfg_sha or sha(out/'best.pt')!=done['checkpoint_sha256']:
            raise ValueError('completed training provenance mismatch')
        return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    data=run/'data';meta=json.loads((data/'manifest.json').read_text())
    features=np.load(data/'features.npy',mmap_mode='r')
    weekly=np.load(data/'weekly.npy');labels=np.load(data/'labels.npy')
    train=np.asarray(meta['splits']['train']);valid=meta['splits']['validation']
    model=TemporalEncoder(**architecture(cfg))
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(seed);best=-float('inf');stagnant=0;rows=[]
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['config_sha256']!=cfg_sha:raise ValueError('resume config mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'])
        best,stagnant,rows=state['best'],state['stagnant'],state['rows']
    for epoch in range(len(rows)+1,cfg['max_epochs']+1):
        if stagnant>=cfg['patience']:break
        started=time.monotonic();model.train();losses=[]
        for k in rng.permutation(train):
            nodes=np.flatnonzero(np.isfinite(labels[k]))
            x=torch.from_numpy(sequence(features,int(weekly[k]),nodes,cfg['lookback']))
            y=torch.from_numpy(labels[k,nodes])
            optimizer.zero_grad(set_to_none=True)
            p=predict(model,x,cfg['chunk_size'])
            loss=ranking_loss(p,y)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            losses.append(float(loss.detach()))
        score=validate(model,features,weekly,labels,valid,cfg)
        record=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_rankic=score,
                    seconds=round(time.monotonic()-started,2))
        rows.append(record)
        if score>best+cfg['min_delta']:
            best,stagnant=score,0
            checkpoint(out/'best.pt',dict(state_dict=model.state_dict(),config_sha256=cfg_sha,
                seed=seed,epoch=epoch,validation_rankic=score,architecture=architecture(cfg)))
        else:stagnant+=1
        checkpoint(out/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
             numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
             config_sha256=cfg_sha,best=best,stagnant=stagnant,rows=rows))
        pd.DataFrame(rows).to_csv(out/'training_log.csv',index=False)
        print(json.dumps(dict(seed=seed,**record)),flush=True)
        write(out/'progress.json',dict(state='training',seed=seed,**record))
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    write(out/'complete.json',dict(state='complete',seed=seed,config_sha256=cfg_sha,
           best_epoch=state['epoch'],best_validation_rankic=state['validation_rankic'],
           epochs=len(rows),hit_epoch_cap=len(rows)==cfg['max_epochs'],
           stop_reason='patience' if stagnant>=cfg['patience'] else 'epoch_cap',
           train_weeks=len(train),validation_weeks=len(valid),test_weeks=len(meta['splits']['test']),
           parameters=sum(p.numel() for p in model.parameters()),seconds=sum(x['seconds'] for x in rows),
           checkpoint_sha256=sha(out/'best.pt')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args();fit(args.run,args.seed)
