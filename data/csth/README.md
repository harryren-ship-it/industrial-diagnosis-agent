# The CSTH Dataset · 公开回放子集

## 1. 数据来源与署名（必须保留）

| 项目 | 内容 |
| --- | --- |
| 数据集名 | **The CSTH Dataset**（连续搅拌釜加热器仿真基准） |
| 作者 | Ibrahim Yousef（UBC）、Sirish L. Shah（U. Alberta）、R. Bhushan Gopaluni（UBC） |
| 年份 | 2025 |
| 发布平台 | UBC Dataverse |
| DOI | [10.5683/SP3/8FXNGM](https://doi.org/10.5683/SP3/8FXNGM) |
| 底层机理模型 | Thornhill, N. F., Patwardhan, S. C., & Shah, S. L. (2008). *A continuous stirred tank heater simulation model with applications.* **Journal of Process Control, 18(3), 347–360.** |

### 许可：CC BY-NC 4.0（署名 — 非商业性使用）

- ✅ 允许用于课程作业、科研等**非商业**目的；允许复制、再分发、改编。
- ✅ **必须保留**上述署名（作者、标题、DOI、许可）。
- ❌ **不得用于任何商业用途**。
- 再分发本目录内容时，本文件（含署名与许可说明）必须一并保留。

---

## 子集与复现

保留上游验证集 900 条、测试集 1,800 条，从训练集按标签分层抽取 3,000 条。每条记录有 200 个采样点，三个变量依次为冷却水流量、液位和温度。数组整理为 float32 并写入 NPZ，标签保留正常和故障两类。原始文件哈希、抽样种子和数据形状见 [manifest.json](manifest.json)。

从仓库根目录运行以下命令，输出两组特征在完整测试集上的 AUC、召回率、误报率和混淆矩阵。

~~~bash
python scripts/run_csth_bench.py --no-figures --out-dir outputs/csth
~~~

## 9. 引用格式

```bibtex
@misc{yousef2025csth,
  title     = {The CSTH Dataset},
  author    = {Yousef, Ibrahim and Shah, Sirish L. and Gopaluni, R. Bhushan},
  year      = {2025},
  publisher = {UBC Dataverse},
  doi       = {10.5683/SP3/8FXNGM},
  note      = {Licensed under CC BY-NC 4.0}
}

@article{thornhill2008csth,
  title   = {A continuous stirred tank heater simulation model with applications},
  author  = {Thornhill, Nina F. and Patwardhan, Sachin C. and Shah, Sirish L.},
  journal = {Journal of Process Control},
  volume  = {18},
  number  = {3},
  pages   = {347--360},
  year    = {2008}
}
```
