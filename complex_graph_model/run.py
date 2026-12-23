"""Standalone driver for the frozen graph core and its native input-panel schema."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from common import pd,sha,write,now,load_config,verify_sources


def validate_scope(cfg):
    start,end=map(pd.Timestamp,cfg['historical_test'])
    if start>end or start.year!=2025 or end.year!=2025:raise ValueError('This delivery tests 2025 only; choose a 2025 test interval')
    fixed=dict(lookback=22,alpha_horizon=22,risk_horizon=66,graph_lookback=50,embedding=32,graph_hidden=16,heads=4,layers=2,
        dropout=.1,learning_rate=.001,weight_decay=.0001)
    for key,value in fixed.items():
        if cfg[key]!=value:raise ValueError(f'{key} is fixed in this archived core; change code in a separate experiment')


def execute(run):
    cfg=load_config(run);validate_scope(cfg)
    if (run/'complete.json').exists():raise SystemExit('Completed experiment is read-only; choose a new --run directory')
    verify_sources(run)
    jobs=[('prepare',['prepare.py']),('independent_reference',['audit.py'])]
    jobs += [(f'{v}_{s}',['train.py','--variant',v,'--seed',str(s)]) for v in cfg['variants'] for s in cfg['seeds']]
    jobs += [('evaluate',['evaluate.py'])]
    for name,args in jobs:
        log=run/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
        write(run/'status.json',dict(state='running',job=name,updated_shanghai=now(),log=str(log)))
        print(f'{name}: {log}',flush=True)
        with log.open('a') as output:subprocess.run([sys.executable,'-u',str(run/'source'/args[0]),*args[1:],'--run',str(run)],
            stdout=output,stderr=subprocess.STDOUT,check=True)
    if cfg.get('dataset_kind')=='synthetic_demo':
        p=run/'evaluation/README.md';p.write_text('> **Synthetic demonstration / 合成数据演示，所有数值均不是真实业绩。训练期缩短为2023年6—12月，每种结构仅一个种子、一轮；下方2019—2023及三种子描述为正式研究协议。**\n\n'+p.read_text())
        done=json.loads((run/'evaluation/complete.json').read_text());done['files']['README.md']=sha(p);done['dataset_kind']='synthetic_demo';write(run/'evaluation/complete.json',done)
    verify_sources(run)
    write(run/'complete.json',dict(state='complete',dataset_kind=cfg['dataset_kind'],updated_shanghai=now(),config_sha256=sha(run/'config.json')))
    write(run/'status.json',dict(state='complete',updated_shanghai=now(),report=str(run/'evaluation/README.md')))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/model.json');p.add_argument('--run',type=Path,required=True)
    p.add_argument('--demo',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args();run=a.run.resolve()
    if a.resume:execute(run);return
    if run.exists() and any(run.iterdir()):raise FileExistsError('choose an empty run directory')
    path=a.config.resolve();cfg=json.loads(path.read_text());validate_scope(cfg);run.mkdir(parents=True,exist_ok=True)
    if a.demo:
        from examples.generate_demo import generate
        cfg.update(generate(run/'demo_inputs',cfg['factor_ids']))
        cfg.update(dataset_kind='synthetic_demo',train=['2023-06-01','2023-12-31'],seeds=[9000],max_epochs=1,torch_threads=1,chunk_size=64)
    else:
        for key in ('library','screen_config','market','daily_quote','pure_reference_predictions'):
            if cfg.get(key):cfg[key]=str((path.parent/cfg[key]).resolve())
    library=json.loads(Path(cfg['library']).read_text());extra=json.loads(Path(cfg['screen_config']).read_text())
    inputs=[Path(cfg['library']),Path(cfg['screen_config']),Path(library['cube']),Path(cfg['daily_quote'])]
    inputs += [Path(cfg['market'])/name for name in ('stock_quote_data.pqt','intraday_vwap.pqt','st_info.pqt','universe.pqt','universe_amount.pqt')]
    inputs += [Path(extra['sources'][ident]['path']) for ident in cfg['factor_ids'] if ident not in library['factor_ids']]
    if cfg.get('pure_reference_predictions'):inputs.append(Path(cfg['pure_reference_predictions']))
    for f in inputs:
        if not f.is_file():raise FileNotFoundError(f'Provide native-schema inputs, or use --demo: {f}')
    source=run/'source';source.mkdir()
    for f in (ROOT/'src').glob('*.py'):shutil.copy2(f,source/f.name)
    cfg.update(created_shanghai=now(),protected_inputs={str(f):sha(f) for f in inputs},source_sha256={f.name:sha(f) for f in source.glob('*.py')})
    write(run/'config.json',cfg)
    try:execute(run)
    except Exception as exc:
        write(run/'status.json',dict(state='failed',error=repr(exc),updated_shanghai=now()));raise


if __name__=='__main__':main()
