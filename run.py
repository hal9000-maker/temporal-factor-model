"""Portable, sequential entry point. Data and weights remain in the ignored run folder."""
import argparse
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from common import sha,write,now,load_config,validate_2025_test


def execute(run):
    cfg=load_config(run)
    if (run/'complete.json').exists():raise SystemExit('Completed run is read-only; choose a new --run directory')
    jobs=[('prepare',['prepare.py'])]+[(f'train_{seed}',['train.py','--seed',str(seed)]) for seed in cfg['seeds']]
    jobs+=[('evaluate',['evaluate.py'])]
    for name,arguments in jobs:
        output=run/'logs'/f'{name}.log';output.parent.mkdir(exist_ok=True)
        write(run/'status.json',dict(state='running',job=name,updated=now(),log=str(output)))
        print(f'{name}: {output}',flush=True)
        with output.open('a') as log:
            subprocess.run([sys.executable,'-u',str(run/'source'/arguments[0]),*arguments[1:],'--run',str(run)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    if cfg.get('dataset_kind')=='synthetic_demo':
        (run/'DEMO_ONLY.md').write_text('合成数据演示。所有收益、IC和图表均不是真实市场表现，不能用来评价策略。\n')
        report=run/'evaluation/README.md'
        report.write_text('> **合成数据演示，不是真实回测。** 本演示只用2023年9—12月训练、每种子2轮；下方2019—2023等文字描述正式研究预设。所有演示数值均由虚构数据产生。\n\n'+report.read_text())
        record=json.loads((run/'evaluation/complete.json').read_text())
        record['dataset_kind']='synthetic_demo';record['files']['README.md']=sha(report)
        write(run/'evaluation/complete.json',record)
    write(run/'complete.json',dict(state='complete',updated=now(),dataset_kind=cfg.get('dataset_kind'),
        report=str(run/'evaluation/README.md'),config_sha256=sha(run/'config.json')))
    write(run/'status.json',dict(state='complete',updated=now(),report=str(run/'evaluation/README.md')))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/model.json')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--demo',action='store_true',help='generated synthetic data; no proprietary data required')
    parser.add_argument('--resume',action='store_true',help='resume an unfinished frozen run')
    args=parser.parse_args();run=args.run.resolve()
    if args.resume:
        if not (run/'config.json').exists():raise ValueError('no frozen config to resume')
        execute(run);return
    if run.exists() and any(run.iterdir()):raise FileExistsError('choose an empty run directory')
    run.mkdir(parents=True,exist_ok=True)
    config_path=args.config.resolve();cfg=json.loads(config_path.read_text())
    validate_2025_test(cfg['historical_test'])
    if args.demo:
        from examples.generate_demo import generate
        factor_file,market_file=generate(run/'demo_inputs',cfg['factor_ids'])
        cfg.update(factor_file=str(factor_file),market_file=str(market_file),dataset_kind='synthetic_demo',
            train=['2023-09-01','2023-12-31'],max_epochs=2,torch_threads=1)
    else:
        for name in ('factor_file','market_file'):
            cfg[name]=str((config_path.parent/cfg[name]).resolve())
        factor_file,market_file=Path(cfg['factor_file']),Path(cfg['market_file'])
        if not factor_file.is_file() or not market_file.is_file():
            raise FileNotFoundError('Provide your own factor/market Parquet files, or use --demo')
    source=run/'source';source.mkdir()
    for p in (ROOT/'src').glob('*.py'):shutil.copy2(p,source/p.name)
    cfg.update(created=now(),protected_inputs={str(p):sha(p) for p in (factor_file,market_file)},
               source_sha256={p.name:sha(p) for p in source.glob('*.py')})
    write(run/'config.json',cfg)
    try:execute(run)
    except Exception as exc:
        write(run/'status.json',dict(state='failed',updated=now(),error=repr(exc)))
        raise


if __name__=='__main__':main()
