# 数据来源与使用范围

## Tennessee Eastman

Cory A. Rieth、Ben D. Amsel、Randy Tran、Maia B. Cook（2017）。*Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation*，Harvard Dataverse。发布方提供公有领域授权，数据使用适用其 User Agreement、Public Domain Dedication 和 Disclaimer of Liability。[数据与完整条款](https://doi.org/10.7910/DVN/6C3JR1)

项目把原始 RData 转为按工况和仿真运行组织的 NPZ，保留 41 个测量变量、11 个操纵变量、运行编号和采样序号。`data/te_advanced_test/manifest.json` 记录原始文件与转换文件的 SHA-256。正常训练子集用于拟合变量解释参照。演示中的轨迹取自该数据集。

## 连续搅拌釜反应器（CSTR）

`data/cstr_subset/` 是项目使用多项式反应器模型生成的九条仿真轨迹，含 4 条正常与 5 条故障轨迹，共 1,272 小时。子集保留观测、故障调度与离线评分所需文件。项目的残差提取、阈值标定、报警与评价代码可直接用于这些数据。完整 122 条轨迹的评测汇总及事件记录见 `results/cstr_monitor/results.json`。原始课程仿真器未随仓库发布。

## The CSTH Dataset

Ibrahim Yousef、Sirish L. Shah、R. Bhushan Gopaluni（2025）。*The CSTH Dataset*，UBC Dataverse。底层连续搅拌釜加热器模型由 N. F. Thornhill、S. C. Patwardhan、S. L. Shah（2008）发表。原数据采用 Creative Commons Attribution-NonCommercial 4.0 International 许可，使用与再分发须保留署名并遵守非商业使用条件。[数据集](https://doi.org/10.5683/SP3/8FXNGM) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

项目将张量转换为 NPZ，对训练集按标签分层抽样，保留原始验证集和测试集。演示展示了部分序列、差分和统计特征。上述数据、转换后的数组及演示内的 CSTH 数据沿用上游许可。[子集说明](data/csth/README.md) · [来源文件与抽样记录](data/csth/manifest.json)
