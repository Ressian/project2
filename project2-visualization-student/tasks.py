"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm,Normalize
import numpy as np
"""
xx（120*160） 的每个数值 = 一朵花的 x₃ 花瓣长候选值，从 0.6 到 7.3 取 160 个值；同一行的 160 个数完全相同。 
yy（120*160）的每个数值 = 该点的 x₄ 花瓣宽候选值，从 -0.1 到 2.8 取 120 个值；同一列的 120 个数完全相同。（这是为了构建一个复合矩阵，既有花瓣长度又有宽度，配合下面的概率矩阵，
即可合成某长·某宽的花瓣属于哪个品种的具体概率的矩阵了）
region —— 模型的类别判定（120×160）0 = setosa（山鸢尾） 1 = versicolor（变色鸢尾） 2 = virginica（维吉尼亚鸢尾）

X —— 实测花朵的长宽的数值（150×2的矩阵），150朵花，其花瓣长度[0]和宽度[1]

y —— "这朵花实际上是什么品种"(150*1的矩阵)——一个 0/1/2 的整数 ———— region的真实值矩阵，上面那个是预测值矩阵

probabilities [120, 160, 3] 指的是三种品种对应3维的可能性矩阵，120*160是花瓣长宽，3是0 1 2三个品种对应的概率2维矩阵
"""

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    color = ["#BBE0D0", "#F7C873", "#E9A6C0"]  # 可选颜色,这里还原教案里选的三种颜色了,RGB编码

    norm_color = BoundaryNorm([-0.1, 0.1, 1.1, 2.1], len(color))

    label=["setosa", "versicolor", "virginica"]

    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # contourf 画预测类别区域，scatter 叠加观测点集，标注花瓣长/宽的轴名称及 cm 单位。输出 logistic_regions.png、forest_regions.png
    cmap = ListedColormap(color)#用给的有限颜色列表直接构造一个色表

    ax.contourf(xx, yy, region, levels=[-0.1,0.1,1.1,2.1],#按照三种不同品种的id(0.1.2)进行颜色等高线区分,注意，要让0，1，2分别位于在level\BoundaryNorm里这四个数构成的三个区间
                cmap=cmap, norm=norm_color, alpha=0.45)

    for cls_idx, cls_name in enumerate(label):
        ax.scatter(
            X[y==cls_idx, 0], X[y==cls_idx, 1],
            c=color[cls_idx],
            edgecolors="k",
            s=25,
            label=cls_name
        )
    ax.legend(
    loc="upper left",   # 位置，是右上角
    frameon=True,        # 白色外框，和样图一致
    scatterpoints=1,     # 图例里面只显示1个圆点（关键！不然会一串点）
    fontsize=16)
    ax.set_xlabel("Petal length x3 (cm)")#设置轴名称
    ax.set_ylabel("Petal width x4 (cm)")
    ax.set_xlim(xx.min(), xx.max())#设置显示范围
    ax.set_ylim(yy.min(), yy.max())

"""def plot_regions(ax, xx, yy, region, X, y):
    #ax就是创建好了的画布及其画笔
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    #contourf 画预测类别区域，scatter 叠加观测花朵，标注花瓣长/宽及 cm 单位。输出 logistic_regions.png、forest_regions.png
    """"""contourf([X, Y,] Z, [levels], **kwargs)的参数及其作用
       1. **X, Y**：网格坐标，可以是两个一维数组（一个作为x轴，一个作为y轴），或者两个二维数组（一个物品的两种属性构成的取值矩阵），当作xy轴的构成
       2. **Z**：二维数组，形状 `(M,N)`，M=len (Y), N=len (X)就是长宽必须和上面那两个一样，即一个物品的另一种属性值，据此值画出等高线f(x,y)
       3. **levels**：控制等值分层（非常常用）,就是等高线的取值
       4. **cmap**：颜色映射，`cmap='jet'` / `'coolwarm'` / `'viridis'` / `'terrain'`#就是等高线什么颜色或等高线以下的颜色
       5. **alpha**：透明度 0~1
       6. **vmin, vmax**：颜色映射上下限，截断 Z 的显示范围
       7. **hatches**（仅 contourf）：填充纹理，`hatches=['/', '\\', '-']`，论文黑白图很有用"""""""
scatter(x, y, s=None, c=None, marker=None, cmap=None, alpha=None, edgecolors=None, **kwargs)
- **x, y**：一维数组 / 列表，每个点的横、纵坐标（一一对应）
- **s**：点的大小，可以是固定值，也可以传数组，**每个点大小不一样**
  - 注意：s 是面积，不是半径！
- **c**：点的颜色或者需要颜色映射的数组
  - 传固定颜色：`c='red'`、`c='#ff0000'`
  - 传一维数组：按数值映射颜色（配合 `cmap`，和 contourf 的 cmap 通用）
- **marker**：点形状
  - `'o'` 圆形（默认）、`'s'`正方形、`'^'`上三角、`'*'`星号、`'x'`叉号
- **alpha**：透明度 0~1
- **edgecolors**：点边框颜色，比如 `edgecolors='black'` 给圆点加黑边，论文很好看
- **cmap**：颜色映射，`'coolwarm'`、`'viridis'`、`'jet'`，和 contourf 通用
- **vmin, vmax**：c 对应的颜色范围上下限
    #流程：原始值 → norm归一化到0~1 → cmap映射成颜色
"""

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    #三个子图各画一个类别的概率，probabilities[...,k] 对应 class_names[k]，统一 0–1 色标 + 有意义的 colorbar。输出 logistic_probabilities.png、forest_probabilities.png
    type=0#从0开始遍历，也就是品种1开始遍历
    for ax in axes:#其实这里可以写为for type, ax in enumerate(type):的，这波c++思维了
        im=ax.contourf(xx, yy, probabilities[:120,:160,type],
                    levels=np.linspace(0, 1, 11),#从0-1分10（11-1）个图层过渡变化颜色
                    cmap='coolwarm',
                    norm=Normalize(0,1)
        ,alpha=0.45)
        ax.set_title(class_names[type])
        plt.colorbar(im,ax=ax)#`plt.colorbar()`**颜色条，用来解释 contourf /scatter 的颜色代表多少数值**

        #以下的图片信息和边界同上图
        ax.set_xlabel("Petal length x3 (cm)")
        ax.set_ylabel("Petal width x4 (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        type+=1

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    #画 3D 观测点 + P(virginica)=0.5 决策平面。用 model.coef_/intercept_ 解 w₂x₂+w₃x₃+w₄x₄+b=0 得平面，plot_surface 绘制。注意此模型是原始单位。输出 boundary_3d.png
    # The supplied binary model is fitted in raw feature units.
    w2, w3, w4 = model.coef_[0]#把预测第一个的类型的三个参数（花瓣长宽和sepal宽）的权重拿出来
    b = model.intercept_[0]  # -15.980358...; inputs are in cm 三个权重对应的偏置值
    x2_grid, x3_grid = np.meshgrid(X[:,0], X[:,1])

    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4#由w₂x₂+w₃x₃+w₄x₄+b=0解得x4的值
    ax.plot_surface(x2_grid, x3_grid, x4_grid,alpha=0.25, color="#cccccc",shade=False,label="model's predict")
    ax.set_ylabel("Petal length x3 (cm)")
    ax.set_zlabel("Petal width x4 (cm)")
    ax.set_xlabel("Sepal width x2 (cm)")
    ax.scatter(X[y==1,0],X[y==1,1],X[y==1,2],s=50,c="#F7C873",label="versicolor(true)",edgecolors="k",marker='o',zorder=10)
    ax.scatter(X[y == 2, 0], X[y == 2, 1], X[y == 2, 2], s=50, c="#E9A6C0",label= "virginica(true)",edgecolors="k",marker='o', zorder=10)
    ax.legend(#图例同上
        loc="upper left", frameon=True,#边框
        scatterpoints=1, fontsize=16#大小
        ,bbox_to_anchor=(0, 1.1)#上移
    )
    #ax.view_init(azim=-90)#视角改动 elev 25~35：高低- azim -70 ~ -50：旋转


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    #采样 3D 探针网格，按 virginica 概率（p[:,1]，列的顺序要照 classes_ 读）着色，固定 0–1 色标，三个坐标轴都要标注。输出 probability_3d.png
    # Supplement the volume with slices if helpful. Label all three features.
    #这里复用task2的提取x2,x3,x4矩阵（花瓣长宽和花萼宽）的代码
    w2, w3, w4 = model.coef_[0]  # 把预测第一个的类型的三个参数（花瓣长宽和sepal宽）的权重拿出来
    b = model.intercept_[0]  # -15.980358...; inputs are in cm 三个权重对应的偏置值
    x2_grid, x3_grid = np.meshgrid(X[:, 0], X[:, 1])
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4  # 由w₂x₂+w₃x₃+w₄x₄+b=0解得x4的值
    # #文档里说了要11*15*11=1815
    x2=np.linspace(x2_grid.min(), x2_grid.max(), 11)
    x3=np.linspace(x3_grid.min(), x3_grid.max(), 15)
    x4=np.linspace(x4_grid.min(), x4_grid.max(), 11)
    g2,g3,g4=np.meshgrid(x2, x3, x4,indexing="ij")#拼成几个新矩阵
    probes=np.c_[g2.ravel(), g3.ravel(), g4.ravel()]
    p_virginica = model.predict_proba(probes)[:, 1]
    #复用task的图作为底片
    plot_boundary_3d(ax, model, X, y)

    im=ax.scatter(g2.ravel(), g3.ravel(), g4.ravel(), c=p_virginica, cmap='coolwarm', s=6, norm=Normalize(0,1), marker='o')
    plt.colorbar(im, ax=ax,pad=0.12, label="P(virginica)")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    #state = (W, b)weights[e], biases[e] 来自 npz
    #grid (19200 × 2)scaler.transform(网格探针)就是教案里写的那个,19200=120*160,2分别为长和宽
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    w,b=state
    classes = (grid @ w + b).argmax(axis=1).reshape(shape)
    xx=grid[:,0].reshape(shape)
    yy=grid[:,1].reshape(shape)
    plot_regions(ax, xx, yy,classes, X,y)#以下结构复用task1就好了
    ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())  # ← 补：恢复坐标范围
    ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())
    ax.set_xlabel("Petal length x3 (standardized)")  # ← 补：单位不是 cm 了
    ax.set_ylabel("Petal width x4 (standardized)")
    #回放 data/learning_states.npz 里保存的 (W,b)，不重新训练。参数是标准化后的花瓣特征

