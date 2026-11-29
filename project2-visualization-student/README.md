# Project 2 — 鸢尾花分类器可视化（Matplotlib）

用 Matplotlib 把拟合好的分类器在鸢尾花（Iris）数据集上的**预测行为**画出来：二维决策区域与类别概率、三维 $P(\text{virginica})=0.5$ 决策平面与概率探针，外加一个自选扩展 **Learning Replay**（回放训练中保存的 $(W,b)$，观察决策区域随 epoch 的变化）。

课程提供的 `main.py` 负责数据加载、切分、标准化、模型拟合与预测网格计算；**本人实现的部分是 `tasks.py` 的四个必需绘图函数 + `draw_frame` 扩展钩子**，其余为课程提供。报告在 `report/`（Overleaf 模板，XeLaTeX 编译）。

---

## 1. 环境依赖

| 依赖 | 用途 | 本机验证版本 |
| --- | --- | --- |
| Python | 运行环境 | 3.9+ |
| NumPy | 网格与矩阵运算 | 1.26 |
| Matplotlib | 全部绘图 | 3.9 |
| scikit-learn | Iris 数据、LR / RF 模型、StandardScaler | 1.6 |
| Pillow | GIF 编码（扩展动画） | 11 |

> 注意：默认 Python 环境可能缺少 scikit-learn；本机验证使用的是依赖齐全的 Anaconda 环境。

安装与运行：

```bash
python -m pip install -r requirements.txt
python main.py                 # 骨架状态：报告 6 个 unfinished calls
python main.py --completed     # 补全后：全通过则退出码 0
```

`main.py` 依次保存 6 张核心图到 `outputs/`。四个必需函数之所以产生 6 张图，是因为 Task 1 的两个函数各被两个分类器（logistic / forest）调用一次。

---

## 2. 数据与方法

- **数据**：Iris 150 朵花，三类 setosa(0) / versicolor(1) / virginica(2)。
- **二维特征**：花瓣长 $x_3$、花瓣宽 $x_4$（cm），`X[:,0]` 与 `X[:,1]`。
- **三维特征**：花萼宽 $x_2$、花瓣长 $x_3$、花瓣宽 $x_4$，二分类模型只用 100 朵非 setosa 花，`classes_=[1,2]`。
- **切分**：30% 分层切分（105 训练 / 45 验证，随机种子 42）；`StandardScaler` 只在训练集拟合。
- **探针网格**：`np.meshgrid(np.linspace(.6,7.3,160), np.linspace(-.1,2.8,120))` → `np.c_[xx.ravel(), yy.ravel()]` 摊平成 19200 行 → 模型预测 → `region`（120×160）与 `probabilities`（120×160×3）。

关键数据对象：`X` 是真实花朵、`y` 是真实标签、`xx/yy` 是假想位置、`grid` 是摊平的探针、`region` 是模型预测的类别、`probabilities` 是各类概率。`y`（散点颜色）= 已知答案，`region`（背景颜色）= 模型判断，二者不一致处即为误分或重叠区。

---

## 3. 实现要点（TODO A–D + 扩展）

| TODO | 函数 | 要点 |
| --- | --- | --- |
| A | `plot_regions` | `contourf` 铺类别区域 + `scatter` 叠加观测点；半整数边界分箱；轴标注 cm |
| B | `plot_probabilities` | 每类一个子图；`Normalize(0,1)` 固定色标；`ax.figure.colorbar` |
| C | `plot_boundary_3d` | 解 $w_2x_2+w_3x_3+w_4x_4+b=0$ 得平面；`plot_surface`；原始厘米单位 |
| D | `plot_probability_3d` | 三维探针按 `p[:,1]` 着色；固定 0–1 色标；三轴标注 |
| 扩展 | `draw_frame` | 回放保存的 $(W,b)$；`(grid @ w + b).argmax(1).reshape(shape)` |

### 3.1 为什么 `levels` 用半整数边界

类别是离散整数 0/1/2，`contourf` 填的是“相邻边界之间”的区域，$N$ 个边界只产生 $N-1$ 个色块。用 `[0,1,2]` 只能切出两个区间、少一类，且端点类压在边界线上。改用 `[-0.5,0.5,1.5,2.5]`（本项目用等价的 `[-0.1,0.1,1.1,2.1]`），三个类别各落在一个区间正中，与 `ListedColormap` 三色一一对应。通用规律：$K$ 个整数类别需要 $K+1$ 个边界。

### 3.2 颜色映射管线

数值 → `Normalize`（`vmin`→0、`vmax`→1，线性压缩）→ `Colormap`（查表成 RGB）→ `colorbar`（同一 norm+cmap 复制出的图例）。三类离散值用 `ListedColormap` + `BoundaryNorm`；概率连续值用 `Normalize(0,1)` + 密集 `levels`。`contourf` 与 `scatter` 必须共用同一套 `cmap/norm`，否则点色与背景类别对不上。概率图若不固定 0–1，各面板会按自身 min/max 拉伸，颜色不可比。

### 3.3 3D 概率图与报错处理

- `TypeError: scatter() missing 1 required positional argument: 'ys'`：3D `scatter` 必须显式接收 `xs, ys, zs` 三个坐标，不能把 `(N,3)` 矩阵用 `.T` 一次传入。解决：拆成三个 `ravel()`。
- 概率列索引：二分类 `classes_=[1,2]`，virginica 是第 1 列 `p[:,1]`；三分类才是第 2 列 `probabilities[...,2]`。
- `Glyph ... missing from DejaVu Sans`：标签含中文导致字体缺字形。解决：全部改英文标签（适配作业），或配置中文字体。
- 样式：`plt.colorbar(..., pad=0.12)` 的 `pad` 越大色条越靠右、`shrink` 控高度；`ax.legend(loc="upper left", bbox_to_anchor=(0,1.08))` 的 y>1 把图例移到绘图区上方，配合 `fig.subplots_adjust(top=0.85)` 防止截断。

### 3.4 Task 4：Learning Replay

Task 4 可选“边界+概率组合图”或“学习回放”。由于 Task 3 已叠加平面与概率探针，本项目选择 **Learning Replay**。

素材：`data/learning_states.npz`（`weights` 301×2×3、`biases` 301×3，对应 301 个 epoch）与 `data/learning_history.csv`（`epoch, train_accuracy, val_accuracy`）。

`draw_frame(ax, state, grid, shape, X, y)` 参数来源：

- `state` = `(weights[e], biases[e])`，某 epoch 的参数快照；
- `grid` = 经训练集 scaler 标准化的 19200×2 探针（npz 的 W/b 在标准化特征上训练，必须自行 `transform`）；
- `shape` = `(120,160)`，把一维预测折回二维图。

核心计算：`classes = (grid @ w + b).argmax(axis=1).reshape(shape)`。每帧只换 `state`，其余全部固定——把变化归因于参数更新。

动画用 `FuncAnimation(fig, update, frames=[0,5,...,300], interval=90)`，每帧 `ax.clear()` 后重画，最后 `PillowWriter(fps=12)` 编码成 GIF（61 帧，约 4.9 秒）。

排错记录：曾写成 `plot_regions(ax, classes, xx, yy, X, y)`，参数整体左移一位，代码不报错但图完全错乱（x 轴变 0–2、散点被裁、区域错误）。正确写法是 `plot_regions(ax, xx, yy, classes, X, y)`。此外 `plot_regions` 内写死的“(cm)”标签需覆盖为“standardized”，因为回放坐标是标准化值。

---

## 4. 输出图片

`outputs/`（6 张核心图）：

| 文件 | 内容 |
| --- | --- |
| `logistic_regions.png` / `forest_regions.png` | 二维决策区域：线性平滑 vs 树模型阶梯 |
| `logistic_probabilities.png` / `forest_probabilities.png` | 三类概率图，统一 0–1 色标 |
| `boundary_3d.png` | 三维 $P=0.5$ 决策平面与两类样本 |
| `probability_3d.png` | 三维概率探针 + 决策平面 |

`report/figs/` 另含 `task4_replay_frames.png`（epoch 0/15/75/300 四帧对照）与 `task4_accuracy_curve.png`（准确率曲线，标注 0:26.7% / 15:68.9% / 300:91.1%，与任务书一致）。

自检结果：`python main.py --completed` 输出 6 张图，`Unfinished plotting calls: 0`，退出码 0；logistic 验证准确率 0.9111，forest 0.9556。

---

## 5. 文件说明

- `main.py`：课程提供的数据/模型流水线与绘图调度器。
- `tasks.py`：**本人实现**（TODO A–D + Task 4 扩展，含中文注释与排错记录）。
- `data/learning_states.npz`、`data/learning_history.csv`：课程提供的保存状态与准确率历史。
- `task-sources/Task-1..4.pdf`：课程讲义对应页面。
- `outputs/`：6 张核心图。
- `report/main.tex` + `report/figs/`：实验报告（基于 [SZU 模板](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)，XeLaTeX 编译）。

---

## 6. GitHub 与 Overleaf

- 仓库地址：<https://github.com/Ressian/project2>
- Overleaf：在 <https://cn.overleaf.com/> 新建项目 → Upload Project，上传本仓库 `report/` 目录的 zip（内含 `main.tex` 与 `figs/`），编译器选 **XeLaTeX**。
