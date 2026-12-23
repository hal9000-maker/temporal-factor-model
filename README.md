# Cross-sectional Transformer｜股票面板截面选股

当前版本直接对同一交易日的股票池因子面板训练。**股票是token，Attention在股票维度计算；不输入22天历史序列，不使用时间位置编码或时间池化。**

旧的时序Transformer＋GraphSAGE三任务模型已独立放在[`complex_graph_model/`](complex_graph_model/)，包含核心代码、原生面板数据格式、演示与2025聚合结果；与本页根目录截面模型分别运行。

```text
日期t的合格universe股票 × 32因子
 → 当日截面缩尾/ZScore＋缺失标记 → [N_t,64]
 → 共享投影 → [1,N_t,32]
 → 跨股票Transformer Encoder × 2层、4头
 → 逐股票MLP输出 → [N_t]选股分数
 → 同日有效标签统一计算排序损失 → 一次反向传播和参数更新
```

所有日期、所有股票共享一套参数，每个随机种子19,905个参数。没有股票代码位置编码，交换股票顺序后输出相应交换。全截面Attention不能拆成多个互不交互的股票块再拼接，否则会改变模型。

## 看代码

- [`src/network.py`](src/network.py)：跨股票Attention与截面相关性/MSE损失。
- [`src/data.py`](src/data.py)：每个日期读取完整股票上下文，输入集合不依赖未来标签。
- [`src/train.py`](src/train.py)：每日全截面训练、验证早停、一套共享参数。
- [`src/prepare.py`](src/prepare.py)：长表输入、日期截断、当日资格池、日频样本。
- [`src/evaluate.py`](src/evaluate.py)：日频预测和IC、周频调仓、Q1—Q10及成本。
- [`src/portfolio.py`](src/portfolio.py)：实际股数、先卖后买、成本和现金预算。

## 环境与演示

Python 3.11。演示仅生成虚构数据，每个种子2轮，训练期缩短至2023年9—12月。**演示收益和IC不是实际业绩。**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --demo --run runs/demo
```

Windows激活命令为`.venv\Scripts\activate`。

## 使用自己的面板

配置在[`configs/model.json`](configs/model.json)，文件路径相对配置目录。

|文件|必需列|含义|
|---|---|---|
|`data/factors.parquet`|`Date`, `Code`, 配置指定的32因子列|收盘时已知的因子日值，缺失保留NaN|
|`data/market.parquet`|`Date`, `Code`, `execution_price`, `eligible`, `tradable`|一致复权早盘VWAP、当日股票池资格、执行日可交易标记|

Date必须日度、Code为字符串，股票日期键唯一。市场表日期定义完整交易日历。`eligible`需要你按历史universe、ST、交易状态等规则提供；适配器不自动认证资格或PIT。

```bash
python run.py --config configs/model.json --run runs/experiment_01
python run.py --run runs/experiment_01 --resume
```

已有完成目录拒绝覆盖，改变参数应另建目录。旧时序运行目录不能用于本版本续跑。输入和源码指纹会冻结核验。

## 训练协议

- 训练2019—2023、验证2024，测试仅2025-01-01至2025-12-31。未来5日标签为`VWAP[t+6]/VWAP[t+1]-1`，转为当日有效标签股票的截面秩。
- **使用每日面板训练和验证，不再只抽周末训练。**每个日期单独组成完整上下文，所有股票同时参与前向，整个截面只做一次优化器更新。
- 输入只取当日32个因子，逐因子在资格池中1%/99%缩尾、ZScore。部分缺失置0并附标记；只有32列全部无有效值的股票被排除，未设置原来的80%或22日历史覆盖门槛。
- 股票上下文由当日资格和当日特征决定。未来标签缺失仅遮罩损失，**不得据此从Attention输入中删除股票**。每个训练/验证日期至少100个有效标签；实际资格池、上下文及标签股票数见生成的`coverage_daily.csv`。
- 排序损失为`0.85*(1-Pearson(预测分数,收益秩))+0.15*MSE`；验证报告真实Spearman RankIC。训练/验证标签必须完整结束于各自阶段内。
- 股票维Transformer两层、4头、隐藏32维；无位置编码或时间池化。AdamW学习率0.001、weight decay0.0001，最多30轮，验证连续5轮未改善早停。
- 三个固定种子9000/9001/9002，按验证选各自轮次，测试分数截面秩固定等权集成，不挑测试赢家。
- 每日预测和报告日频IC，另外报告周频对齐IC；周频调仓、前10%纯多头，下个交易日VWAP执行，0/5/10bps、先卖后买且不融资。基准使用相同上下文股票池。
- 所有日期和估值截至2025年末；即使文件有更晚日期也会先截断。配置加载拒绝跨出2025年的测试配置。完整股票Attention计算量随股票数平方增长，真实面板训练比演示耗时明显更长，不通过分股票块来近似。

Fitness为`Sharpe*sqrt(abs(年化复合收益)/max(日均实际双边换手,0.125))`，年化半边换手另报。

## 成绩与边界

**正式训练与2025历史检验已完成（上海时间2026-12-22 23:47）。**周频前10%纯多头、扣5bps：集成年化35.62%、夏普2.10、最大回撤11.06%；同池等权42.30%，简单因子合成47.23%。模型尚未超过这两个收益基准。5日预测日频RankIC为0.0822。完整成本、种子、Q1—Q10及限制见[`docs/research_results.md`](docs/research_results.md)，聚合数据在[`reports/2025/`](reports/2025/)。旧时序版成绩不属于本版本。

因子发现用过更广历史，测试结果曾被查看，因此不称研究全过程独立未见样本外。此次同时改变结构、训练频率和覆盖规则，不能把新旧收益差异只归因于Attention轴。没有行业/Barra中性化，固定成本不代表完整冲击和撮合模型。源码包没有真实数据、预测或权重，原始因子及行情时点正确性仍需独立核验。
