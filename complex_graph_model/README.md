# TimeEncoder–GraphSAGE｜32因子三任务模型

这是同仓库中的独立复杂模型项目。根目录的纯截面Transformer保持原样。这里使用22日因子序列、历史收益相关图，以及收益/Sharpe/回撤三个预测头；**它不是根目录的股票token截面Transformer**。

## 结构与训练

```text
每只股票过去22日 × (32因子 + 32缺失标记)
 → LayerNorm、64→32投影、可学习时间位置编码
 → 两层时间Transformer，四头Attention、时间Attention Pooling
 → 两层门控残差GraphSAGE，32→16→16
 → 三个MLP：22日收益、22日Sharpe、66日最大回撤
```

每个种子24,084参数，股票共享模型。图使用信号日及之前50个交易日的`close/pre_close-1`相关性，阈值0.6、每股至多15个邻居，相关系数归一化加权；无邻居时不删除股票。时间编码可以按股票分块，图聚合仍在完整节点集合进行。无dropout的分块前向及梯度已与原网络核对。

日频因子在当时资格池做1%/99%缩尾、ZScore；信号日因子和22日整体覆盖均至少80%，缺失置0并附标记。只在自然周末信号日构图和训练/推断，股票池不按未来标签覆盖过滤。

标签从次日早盘VWAP入场：22日收益`P[t+23]/P[t+1]-1`；22个日对数收益的年化Sharpe；66日正向最大回撤，包括入场净值1。收益减同候选池均值后转秩，共同标量不改变排序。各标签按原经验百分位映射至约[-1,1]。

每头损失`0.85*(1-Pearson(预测分数,标签秩))+0.15*MSE`，三头等权平均；不是精确Spearman的梯度。按三头平均验证Spearman选轮。最长标签退出日必须在训练/验证阶段内，因此验证样本仅37周，训练237周。

训练2019—2023、验证2024、**测试仅2025**。AdamW学习率0.001、weight decay0.0001，最多30轮、5轮早停。`graph`和`self_only`各9000/9001/9002三个种子，共六次训练；后者只关闭邻居消息，保留门控、投影和参数形状。

融合固定为`0.5*z(收益头)+0.3*z(Sharpe头)-0.2*z(回撤头)`，每头5%/95%缩尾。三种子融合分数转截面秩后等权集成，不挑测试赢家；收益头单独排序作为诊断。周频、前10%纯多头、次日早盘VWAP执行，实际股数与现金预算、0/5/10bps成本。

## 正式结果

正式六次训练于上海时间2026-12-22 15:56完成。2025周频、前10%纯多头、扣5bps；收益按242个收益日折算252日年化。

|方案|年化收益|夏普|最大回撤|年化半边换手|
|---|---:|---:|---:|---:|
|带图、三头融合|35.23%|2.10|11.79%|17.01|
|关闭邻居信息|32.41%|2.21|8.82%|12.71|
|带图，仅收益头打分|39.75%|2.06|14.10%|18.88|
|原简单时序模型参考|40.71%|2.23|11.73%|17.71|
|简单因子等权合成|48.29%|2.16|15.92%|34.99|
|同股票池等权|42.08%|1.79|18.09%|2.43|

带图提高了相对此结构self_only的收益，但回撤和换手增加、夏普下降；相较简单因子合成未证明组合收益增益。5日周频RankIC：graph为0.05752，self_only为0.06371，简单因子合成为0.07772。

完整[聚合报告](reports/2025/README.md)、[组合/成本/Q1—Q10](reports/2025/portfolio_summary.csv)、[IC](reports/2025/ic_summary.csv)、[三任务指标](reports/2025/head_rankic_summary.csv)、[训练摘要](reports/2025/training_summary.csv)及六份逐轮日志位于`reports/2025/`。覆盖与图质量文件只有日期级数量，不含股票因子、预测或图边。

三头平均验证RankIC受较易预测的风险任务影响，不能直接与单收益头的验证RankIC比较。与原简单时序模型比较时，标签期限、损失和选轮目标不同；只有graph/self_only内部对照主要隔离邻居信息。

## 检查与演示

在此子目录执行，Python 3.11，依赖与根项目相同：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --demo --run runs/demo
```

演示生成110只虚拟股票，缩短为2023年6—12月训练，每结构一个种子、一轮。所有演示收益和IC都是虚构数据，不能用于评价真实效果。正式历史成绩来自冻结生产实验，演示不覆盖它。

## 使用自己的输入

此项目保留正式实验的**原生面板读取格式**，不同于根项目的两张长表。配置路径相对`configs/model.json`；下列JSON中的`cube`和`path`需要提供绝对路径。日期与代码轴必须一致，代码为字符串。

|输入|所需结构|
|---|---|
|`data/library.json`|`cube`、`dates`、`codes`、`factor_ids`、`sources`；cube为float64 `.npy`，形状[因子,日期,股票]，sources按因子ID提供来源说明|
|`data/extra_factor_sources.json`|`sources: {因子ID: {path: 宽表Parquet路径}}`；补充不在cube中的因子，宽表日期索引、股票列|
|`data/market/stock_quote_data.pqt`|长表列`Date,Code,factor,paused,open,high_limit,low_limit`；factor为价格复权因子|
|`data/market/intraday_vwap.pqt`|`Date,Code`多重索引，列`vwap_093000_093500`，原始未复权早盘VWAP|
|`data/market/st_info.pqt`|日期×股票布尔宽表，True表示ST|
|`data/market/universe.pqt`、`universe_amount.pqt`|日期×股票资格布尔宽表，True表示入池；使用者负责历史资格时点正确性|
|`data/daily_quote.parquet`|长表`Date,Code,close,pre_close`，仅用于历史收益相关图；也可指向包含这些列的stock_quote_data文件|

模型价格使用`VWAP*factor`。可交易筛选为未停牌且开盘不等于涨跌停价，资格再结合ST及两张universe表；这不是逐订单成交可实现性的保证。日历来自library日期轴，截断至2025年末。图字段必须使用正确处理除权的`pre_close`口径。

```bash
python run.py --config configs/model.json --run runs/experiment_01
python run.py --run runs/experiment_01 --resume
```

源码和输入哈希冻结，完成目录拒绝覆盖。新入口替代服务器调度器，不获取其他项目的锁；原数学/训练/回测核心保持原实现。正式报告中的旧纯时序预测参考未随包提供，新运行默认不产生该参考行。可在自有配置中提供`pure_reference_predictions`宽表路径，必须与测试候选池逐值一致。

## 来源与边界

见[源代码指纹](docs/source_provenance.json)。未上传真实行情、因子面板、逐股票预测、模型权重或服务器路径。因子发现使用过更广历史，2025结果已经查看，不称研究全过程独立未见样本外；源PIT仍待独立认证。没有行业/Barra中性化，固定成本未充分模拟冲击与撮合。Fitness分母为实际日均双边换手，0.125为日均下限，年化半边换手另列。

发布前10项性质检查通过，110只虚拟股票、32因子、两种结构的一轮训练与完整回测演示通过；演示检查独立重算了图/标签和现金约束。正式聚合指标亦从冻结收益序列回读复算，详情见[发布核验](docs/release_validation.json)。
