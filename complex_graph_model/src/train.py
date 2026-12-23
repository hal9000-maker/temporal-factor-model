"""Legacy three-task mean loss and mean-head validation, current fixed seed budget."""
import argparse
import json
from pathlib import Path
import time

from common import np,pd,sha,write,load_config,verify_sources,rankic
from base_prepare import verify_data
from prepare import verify_graphs
from data import GraphData
from model import ChunkedGraphModel,rank_mse_loss
import torch


def architecture(cfg):
    return dict(factor_count=len(cfg['factor_ids']),lookback=22,embedding=32,graph_hidden=16,heads=4,dropout=.1)


def forward(model,batch,enabled,cfg):
    return model(batch['sequence'],batch['neighbor'],batch['weight'],batch['node_mask'],
                 graph_enabled=enabled,chunk_size=cfg['chunk_size'])


def validate(model,data,enabled,cfg):
    model.eval();values=[[],[],[]]
    with torch.inference_mode():
        for k in data.graph_meta['splits']['validation']:
            b=data.get(k);p=forward(model,b,enabled,cfg)[0].numpy();target=b['target'][0].numpy()
            for task in range(3):
                r=rankic(p[:,task],target[:,task])
                if r is not None:values[task].append(r)
    if not all(values):raise ValueError('missing validation task')
    heads=[float(np.mean(a)) for a in values]
    return float(np.mean(heads)),heads


def save(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def fit(run,variant,seed):
    run=Path(run);cfg=load_config(run);verify_sources(run);verify_data(run);verify_graphs(run)
    out=run/'training'/f'{variant}_{seed}';out.mkdir(parents=True,exist_ok=True)
    signature=sha(run/'config.json')
    if (out/'complete.json').exists():
        done=json.loads((out/'complete.json').read_text())
        if done['config_sha256']!=signature or done['checkpoint_sha256']!=sha(out/'best.pt'):raise ValueError('completed training changed')
        return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    rng=np.random.default_rng(seed);data=GraphData(run)
    model=ChunkedGraphModel(**architecture(cfg));optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    enabled=variant=='graph';best=-float('inf');stagnant=0;rows=[]
    if (out/'last.pt').exists():
        old=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if old['config_sha256']!=signature:raise ValueError('resume config mismatch')
        model.load_state_dict(old['model']);optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['torch_rng']);rng.bit_generator.state=old['numpy_rng']
        best,stagnant,rows=old['best'],old['stagnant'],old['rows']
    for epoch in range(len(rows)+1,cfg['max_epochs']+1):
        if stagnant>=cfg['patience']:break
        started=time.monotonic();model.train();losses=[]
        for k in rng.permutation(data.graph_meta['splits']['train']):
            b=data.get(k);optimizer.zero_grad(set_to_none=True)
            p=forward(model,b,enabled,cfg);loss=rank_mse_loss(p,b['target'],b['node_mask'])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        score,heads=validate(model,data,enabled,cfg)
        record=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_mean_head_rankic=score,
             alpha_rankic=heads[0],sharpe_rankic=heads[1],mdd_rankic=heads[2],seconds=round(time.monotonic()-started,2))
        rows.append(record)
        if score>best+cfg['min_delta']:
            best,stagnant=score,0
            save(out/'best.pt',dict(state_dict=model.state_dict(),config_sha256=signature,
                epoch=epoch,validation_rankic=score,architecture=architecture(cfg),variant=variant,seed=seed))
        else:stagnant+=1
        save(out/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),
            numpy_rng=rng.bit_generator.state,config_sha256=signature,best=best,stagnant=stagnant,rows=rows))
        pd.DataFrame(rows).to_csv(out/'training_log.csv',index=False)
        write(out/'progress.json',dict(state='training',variant=variant,seed=seed,**record))
        print(json.dumps(dict(variant=variant,seed=seed,**record)),flush=True)
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    write(out/'complete.json',dict(state='complete',variant=variant,seed=seed,config_sha256=signature,
        checkpoint_sha256=sha(out/'best.pt'),best_epoch=checkpoint['epoch'],best_validation_rankic=checkpoint['validation_rankic'],
        epochs=len(rows),hit_epoch_cap=len(rows)==cfg['max_epochs'],stop_reason='patience' if stagnant>=cfg['patience'] else 'epoch_cap',
        parameters=sum(p.numel() for p in model.parameters()),seconds=sum(a['seconds'] for a in rows),
        train_weeks=len(data.graph_meta['splits']['train']),validation_weeks=len(data.graph_meta['splits']['validation'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--variant',choices=['graph','self_only'],required=True);parser.add_argument('--seed',type=int,required=True)
    a=parser.parse_args();fit(a.run,a.variant,a.seed)
