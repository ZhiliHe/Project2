# Project 2 · Iris 分类器可视化

用 Matplotlib 回答一个问题：**拟合好的分类器到底预测了什么？**
项目在 Iris 数据上比较两个分类器的二维决策区域与类别概率，把二分类模型的 0.5 决策边界画进三维特征空间，再用三维概率体展示同一模型的置信度分布，最后附一个"回放 301 个保存状态"的扩展，回答*训练过程中预测区域是怎么变的*。

![Task 1](outputs/logistic_regions.png)

> 题目原文（英文）见 [`docs/assignment-brief.md`](docs/assignment-brief.md)；
> 实验报告为 [`report/main.tex`](report/main.tex)（SZU 实验报告模板，XeLaTeX）；编译后得到 `main.pdf`，方式见第 8 节。
> 正文的强调一律不加粗，只用文字表述，避免中文字体被伪加粗。
> 仓库地址：<https://github.com/ZhiliHe/Project2>（已对助教与老师开放）。

---

## 1. 快速开始

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 生成 6 张必需图（Task #1–3）
python extension.py            # 生成 Task #4 扩展的 2 张图 + 1 个动画
```

- `main.py --completed` 在仍有 `NotImplementedError` 时以**非零码退出**，可直接当作"代码是否完成"的自检。
- 全部图用 `Agg` 后端离屏渲染，无需图形界面；输出写入 `outputs/`（可用 `--out` 改）。

## 2. 目录结构

```
project2-visualization-student/
├── main.py                     # 题目提供：数据管线 + 建模 + 出图调度（未修改）
├── tasks.py                    # 本人实现：四个绘图函数 + 全图统一的可视化约定
├── extension.py                # 本人实现：Task #4 保存状态回放
├── requirements.txt            # 依赖清单
├── data/
│   ├── learning_states.npz     # 题目提供：301 组 (W, b)，W 形状 (2, 3)、b 形状 (3,)
│   └── learning_history.csv    # 题目提供：301 行训练 / 验证准确率
├── task-sources/               # 题目提供：讲义 PDF（Task 1–4）
├── docs/
│   └── assignment-brief.md     # 题目原文（原 README 内容，原样保留）
├── outputs/                    # 运行结果，见第 4 节
└── report/
    ├── main.tex                # 实验报告（深圳大学实验报告模板，XeLaTeX）
    └── figs/                   # 报告中引用的 8 张图（来自 outputs/）
```

## 3. 模块职责与数据流

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `main.py` | 载入 Iris → 分层划分 105/45 → 拟合标准缩放器与两个分类器 → 在 160×120 探针网格上预测 → 逐个调用绘图函数并保存 | 题目提供的管线，**未做任何修改**；`--completed` 控制退出码 |
| `tasks.py` | 四个绘图函数：`plot_regions`、`plot_probabilities`、`plot_boundary_3d`、`plot_probability_3d`，以及扩展用的 `draw_frame` | 只画图、不拟合；配色/坐标轴/图例统一；每个函数返回若干统计量 |
| `extension.py` | 复现同一套划分与网格，读取 301 个保存状态，逐状态重绘并出图、出动画 | 不重新训练；用 CSV 校验重算准确率 |

数据流：`main.py` 产出 `region` / `probabilities` / 拟合好的 `model3`，`tasks.py` 只消费这些数组；`extension.py` 复用 `tasks.draw_frame`，把 `(W, b)` 当作已拟合模型直接前向计算。

## 4. 输出清单

| 文件 | 对应任务 | 内容 |
| --- | --- | --- |
| `outputs/logistic_regions.png` | Task #1 | 逻辑回归的预测区域 + 150 朵实测花 + 错区黑圈 |
| `outputs/logistic_probabilities.png` | Task #1 | 三类概率各一面板，统一 0–1 色标 |
| `outputs/forest_regions.png` | Task #1 | 随机森林，同一网格、同一坐标轴 |
| `outputs/forest_probabilities.png` | Task #1 | 随机森林的三类概率（台阶状） |
| `outputs/boundary_3d.png` | Task #2 | `P(virginica)=0.5` 的决策平面 + 100 朵花 |
| `outputs/probability_3d.png` | Task #3 | 1815 个探针的 `q = P(virginica)` 三维概率体 |
| `outputs/extension_replay.png` | Task #4 | 8 个 epoch 的预测区域快照 |
| `outputs/extension_learning.png` | Task #4 | 训练/验证准确率曲线 + state 300 仍判错的 4 朵花 |
| `outputs/extension_replay.gif` | Task #4 | 301 个状态的回放动画（101 帧） |

## 5. 关键实现说明

- **统一可视化约定**：setosa 蓝 `#0072B2`、versicolor 橙 `#E69F00`、virginica 绿 `#009E73`（Okabe–Ito 色盲友好）；填充色=模型预测，圆点=实测花按其**真实**物种着色，边界与圈线统一 `#222222`。
- **同一探针网格**：`160 × 120 = 19,200` 个位置，`x₃ ∈ [0.6, 7.3]`、`x₄ ∈ [−0.1, 2.8]` cm；两个分类器、两张区域图、两张概率图全部落在同一坐标上，可逐格比较。
- **Task #1**：`predict_proba → argmax → model.classes_ → reshape`；`contourf` 填充，`contour` 在 0.5/1.5 级画分界，`scatter` 叠花；花落在异色区域时画黑圈并在图例里计数。
- **Task #2**：由 `s = w₂x₂ + w₃x₃ + w₄x₄ + b = 0` 解出 `x₄`，`plot_surface` 画面；超出花瓣宽测量盒的部分裁剪掉，并标注拟合方程与讲义的校验点（`x₂=3.00, x₃=5.00 → x₄≈1.57 cm`）。
- **Task #3**：`classes_ = [1, 2]`，所以 `predict_proba[:, 1]` 才是 `P(virginica)`；固定 0–1 色标，接近 0.5 的探针用空心方块标出决策面。
- **Task #4**：`draw_frame(ax, state, grid, shape, X, y, scaler=None)` 按保存的 `(W, b)` 直接前向，`scaler` 可选（用于把标准化输入和厘米坐标对上）；动画用 `PillowWriter` 输出 GIF。

## 6. 依赖与数据

- Python ≥ 3.10；`numpy`、`matplotlib`、`scikit-learn`、`Pillow`（版本区间见 `requirements.txt`）。
- Iris 数据由 `sklearn.datasets.load_iris()` 自带，**无需外部下载**。
- `data/learning_states.npz` 与 `data/learning_history.csv` 由题目提供，仓库内已包含，可直接复现 Task #4。
- 随机性只来自 `random_state=42` 的划分与随机森林，重跑结果一致。

## 7. 结果速览

| 分类器 | 训练准确率（105 朵） | 验证准确率（45 朵） | 落在错误区域（150 朵） |
| --- | --- | --- | --- |
| 逻辑回归 | 103/105 = 98.1 % | 41/45 = 91.1 % | 6 |
| 随机森林 | 104/105 = 99.0 % | 43/45 = 95.6 % | 3 |

二元模型：`s = −0.607x₂ + 2.795x₃ + 2.437x₄ − 15.980`，在 100 朵非 setosa 花上 97/100 分类正确（训练值）。
保存状态回放：state 300 的训练/验证准确率 97.1 % / 91.1 %，与 `learning_history.csv` 逐行一致（最大误差 0.00）。

## 8. 实验报告

`report/main.tex` 基于深圳大学实验报告模板（SZU Experiment Report Template，XeLaTeX），
正文按评分项组织：任务与方法 / 可复现性 / 结果与证据 / 分析与反思，并单列本人贡献。

`report/main.pdf` 是同一份 `main.tex` 在 Overleaf 上用 XeLaTeX 编译的产物（9 页：封面 + 正文 7 页 + 批阅页），与源码同步。
编译方式（任选其一）：

1. **Overleaf**：把 `report/` 整个目录（`main.tex` + `figs/`）打包上传，编译器选 **XeLaTeX**，编译得到 `main.pdf`。
2. **本机**：安装 TeX Live / MiKTeX 后执行
   ```bash
   cd report
   xelatex main.tex && xelatex main.tex
   ```

字体：模板默认用 `Noto Serif CJK SC`；若本机没有该字体，`main.tex` 会自动回退到 TeX Live 自带的
`FandolSong`，因此两种环境都能编译。

