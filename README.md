# Temporal Factor Model｜因子纯时序选股

每只股票独立读取最近22个交易日的32个因子，用两层Transformer预测未来5个交易日收益的截面排序。没有股票关系图、GraphSAGE或跨股票消息。

```text
22日 ×（32因子值＋32缺失标记）
  → LayerNorm → 32维投影＋时间位置编码
  → Transformer × 2（4个注意力头）
  → 时间注意力池化 → MLP → 单一收益排序分数
```

模型有20,642个参数。隐藏表示32维是可训练投影，本项目不额外使用PCA。截面只用于每日因子处理、排序损失和选股。

## 最先看哪些代码

- [`src/network.py`](src/network.py)：实际训练使用的完整网络与排序损失。
- [`src/train.py`](src/train.py)：按周截面训练、验证早停、断点与权重保存。
- [`src/common.py`](src/common.py)：去极值、标准化、22日序列、标签和严格时间切分。
- [`src/portfolio.py`](src/portfolio.py)：实际股数、先卖后买、费用与现金约束。
- [`src/evaluate.py`](src/evaluate.py)：三个种子等权集成、IC/RankIC、分组和成本评估。
- [`src/prepare.py`](src/prepare.py)：可移植数据适配器，用你提供的日频Parquet替代原项目的机器路径及生产目录。

前五个源码文件保留正式实验原字节，指纹见[`docs/source_provenance.json`](docs/source_provenance.json)。独立入口与数据适配器是为交付新增的封装，不改变网络、训练损失和组合计算。原生产队列、故障恢复程序与数据提取系统不在本仓库中。

## 安装与演示

Python 3.11；推荐新建虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --demo --run runs/demo
```

Windows激活虚拟环境使用 `.venv\Scripts\activate`。演示自行生成虚构数据，缩短训练期至2023年9—12月、每个种子只跑2轮；所有收益与IC均非真实市场表现。正式配置不使用这个缩短方案。

## 使用自己的数据

准备两个长表，键均为字符串股票代码`Code`与日度`Date`。数据路径在[`configs/model.json`](configs/model.json)，相对配置文件所在目录解析。

|文件|必需列|含义|
|---|---|---|
|`data/factors.parquet`|`Date`, `Code`, 配置中32个因子列|当日收盘已经可获得的最终因子值；缺失保留NaN|
|`data/market.parquet`|`Date`, `Code`, `execution_price`, `eligible`, `tradable`|复权一致的早盘VWAP、信号日资格、执行日可交易标记|

市场表的日期集合定义完整交易日历，不能只提供成交活跃股票的零散日期。资格及可交易标记必须由你的数据适配流程生成，本仓库不自动识别ST、停牌或涨跌停；不能把缺失状态直接当作可交易。`execution_price`应是当日9:30—9:35同口径复权VWAP，复权、成分、因子及交易状态的时点正确性需由数据提供方保证。

```bash
python run.py --config configs/model.json --run runs/experiment_01
# 中断后：
python run.py --run runs/experiment_01 --resume
```

已有完成实验拒绝覆盖；需要改参数时另起目录。源码与输入文件会冻结并校验哈希。正式训练仍需要你自己的真实因子与行情，仓库不提供这些数据或训练权重。

## 正式研究协议

- 训练：2019—2023；验证：2024；测试：2025—2026，现有研究截至2026-11-09。
- 输入：每天在当时合格股票中按列1%/99%去极值并Z-score；不填充因子历史。网络输入中NaN置0，并附独立缺失标记。
- 资格：当日32列至少80%有效，22日序列总体至少80%有效；截面至少100只股票。
- 标签：`VWAP[t+6] / VWAP[t+1] - 1`，再转为当日候选股票的截面秩；信号日`t`收盘以后形成输入。
- 训练和验证都剔除标签跨越各自期末的样本；输入允许使用验证/测试日前已经发生的历史，不读取未来因子。
- 每个自然周最后交易日取一个训练/预测样本，每个样本仍使用22个日频输入。固定模型权重测试2025—2026，不逐年重新拟合。
- AdamW，学习率0.001、weight decay 0.0001；最多30轮，验证RankIC连续5轮未改善停止；只按验证期选轮次。
- 种子9000/9001/9002全部保留，预测按截面秩固定等权集成，不挑测试赢家。
- 周末信号，下个交易日早盘VWAP执行；Q1—Q10均为纯多头，主组合Q10；0/5/10bps实际成交额成本，先卖再买且买入受现金约束，跨年连续持仓。

Fitness采用 `Sharpe * sqrt(abs(年化复合收益) / max(日均实际双边换手, 0.125))`。年化半边换手另列，不充当Fitness分母。

## 解释边界

这些因子曾使用全历史研究筛选；2025—2026结果也已查看，不能把本项目称为整个研究流程的独立未见样本外。没有行业/Barra中性化，可能包含市值、波动等风格暴露。固定费率未建模真实冲击和税费差异；缺价持仓沿用最近价格估值，报告保留陈旧估值占比。

[`docs/research_results.md`](docs/research_results.md)仅展示2025年历史研究的聚合摘要；没有逐股因子值、行情、预测、持仓明细或权重。单机演示不能复现真实研究业绩。
