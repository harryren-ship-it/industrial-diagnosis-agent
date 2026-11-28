# Industrial Diagnosis Agent · 化工过程故障诊断与长期监测预警系统

**SRTP 国家级创新项目**。从反应器的温度、流量和阀位出发，系统回答三个问题：当前窗口最像哪类故障，哪些测点偏离了正常动态，以及设备运行多久后会触发报警。

[打开三案例交互演示](https://harryren-ship-it.github.io/industrial-diagnosis-agent/) · [下载离线演示 ZIP](https://github.com/harryren-ship-it/industrial-diagnosis-agent/releases/download/v1.0.0/industrial-diagnosis-demo.zip) · [查看数据来源与许可](DATA_SOURCES.md)

![交互诊断工作台，展示测试规模、过程轨迹、滑窗判断与变量偏离](assets/diagnosis-workbench.png)

## 三个案例

| 案例 | 系统怎样判断 | 评测结果 |
| --- | --- | --- |
| Tennessee Eastman（TE） | 用正常运行数据学习 52 个过程变量的动态关系，将预测残差送入 XGBoost，逐窗识别正常工况及 20 类故障 | 1,260 条冻结测试轨迹、18,900 个窗口，准确率 **98.54%**，宏平均 F1 **0.9855** |
| 连续搅拌釜反应器（CSTR） | 从物料、能量衡算和执行器信号反解七路残差，独立跟踪传热、反应活性、执行器和温度仪表 | 完整仿真评测中，**246/246 个单故障事件检出**，首次报警延迟中位数 **3.02 分钟** |
| 连续搅拌釜加热器（CSTH） | 比较冷却水流量、液位和温度的波动型特征与水平型特征，区分正常与仪表故障序列 | 在 1,800 条测试序列上，波动型特征的 ROC AUC 为 **0.9945**（归档），本次重新训练为 **0.9947** |

交互演示支持在三个案例之间切换。在 TE 页面可以沿轨迹查看每个窗口的判断和变量偏离，在 CSTR 页面可以对齐报警与注入事件，在 CSTH 页面可以对照同一条信号的原始曲线、差分和统计特征。下载离线演示包并解压，双击 `index.html` 即可使用。仓库中的同一页面位于 `docs/index.html`。

## TE 的 98.54% 如何得到

正常动态模型只用正常训练轨迹拟合。岭回归根据滞后 1、5、10 步的历史值预测当前测量，预测值与实测值之差构成残差。分类器结合残差和过程特征给出类别分数，随后按轨迹独立进行因果指数平滑。变量解释单独使用 120 条正常训练轨迹建立参照。Agent 可用规则或本地 Ollama 将分类和异常测点整理成诊断报告。

主评测取每类 60 条轨迹，使用预先给定的故障起点，取第 161 个采样点起的序列。每窗 100 点、步长 50 点，每类共 900 个窗口。正常窗口中有 41/900 个被判为故障，故障窗口中有 154/18,000 个被判为正常。全部逐类指标与混淆矩阵见[冻结评测结果](results/models/te_advanced/results.json)。

## 本地运行

建议使用 Python 3.12，在仓库根目录执行。冻结模型、带 SHA-256 清单的 TE 测试数据、CSTR 回放子集及 CSTH 分层子集均已随仓库提供。

```bash
git clone --depth 1 https://github.com/harryren-ship-it/industrial-diagnosis-agent.git
cd industrial-diagnosis-agent
python -m venv .venv
# Windows PowerShell 激活命令为 .\.venv\Scripts\Activate.ps1
# macOS 或 Linux 使用 source .venv/bin/activate
python -m pip install -r requirements.txt
```

| 目的 | 命令 |
| --- | --- |
| 复核 TE 的 98.54%，逐项比对冻结指标和混淆矩阵 | `python scripts/evaluate_te_advanced.py` |
| 只检查推理链路，每类取一条轨迹 | `python scripts/evaluate_te_advanced.py --quick` |
| 查看一条故障轨迹的类别、关键测点和诊断报告 | `python scripts/run_te_agent.py --fault 1 --run 26 --no-llm` |
| 对自备 TE 数据逐窗预测 | `python scripts/predict_te_advanced.py --csv process.csv --out outputs/prediction.json` |
| 回放 9 条 CSTR 示例轨迹并生成报警清单 | `python scripts/run_cstr_monitor.py --out-dir outputs/cstr_monitor` |
| 重新训练 CSTH 两组分类器并计算测试指标 | `python scripts/run_csth_bench.py --no-figures --out-dir outputs/csth` |

自备 TE CSV 按 41 个测量变量、11 个操纵变量的顺序排列，每条记录一个时间点，至少 100 行。逐窗输出记录判断最早可用的采样点和未经概率校准的决策分数。CSTR 回放读取观测表，事件注入记录和真值表用于事后评分。完整 CSTR 评测覆盖 122 条仿真轨迹，可在[逐事件结果](results/cstr_monitor/results.json)中核对。[CSTH 归档结果](results/csth/benchmark.json)与[本次重训结果](results/csth/reproduced_metrics.json)分别保留两组特征的数值。

### 从原始数据重训 TE

从 Harvard Dataverse 下载 `TEP_FaultFree_Training.RData` 和 `TEP_Faulty_Training.RData` 到 `data/te_rieth/raw/`，执行以下命令即可按冻结配置训练。独立测试使用仓库随附的模型和数据。[TE 数据集](https://doi.org/10.7910/DVN/6C3JR1)

```bash
python scripts/prepare_te_advanced_data.py --split train --out data/te_advanced_train
python scripts/train_te_advanced.py --out outputs/te_retrained
```

## 代码与许可

`code/models/` 包含 TE 残差模型与分类器，`code/monitor/` 包含 CSTR 监测和 CSTH 特征基准，`code/reporting/` 负责生成诊断说明。`scripts/` 提供训练、推理与评测入口，`results/` 保留可核对的实验记录。

项目原创代码采用 MIT 许可。TE 与 CSTH 数据遵循上游条款，CSTH 数据及其演示片段采用 CC BY-NC 4.0。[MIT 许可证](LICENSE) · [数据署名、处理方式与许可](DATA_SOURCES.md)
