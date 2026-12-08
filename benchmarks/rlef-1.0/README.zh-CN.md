# RLEF

结合物理约束、数值优化与局部强化学习的 EXAFS 自动拟合程序。

**版本 1.0 · 作者 Longfei Hu · MIT 许可证**

[English](README.md) · [上传 GitHub 的步骤](docs/github-upload.zh-CN.md) · [安装](docs/installation.md) · [使用说明](docs/usage.md)

RLEF 由原 `ref` 软件包整理而来。输入吸收谱与 CIF，输出预处理结果、选中的 FEFF 路径、逐路径参数及误差、质量诊断、完整曲线和图片。

![工作流程](docs/assets/workflow.svg)

## 框架

| 环节 | 方法 |
|---|---|
| 单次拟合 Fit | 数值筛选与最终 Larch 约束拟合 |
| 初值与轮次调整 Init | 连续动作 PPO，结合数值优化的候选方案 |
| 路径选择 Path | 离散动作 PPO，从贪心起点搜索可行路径组合 |

以上构成 ARR 框架。每条谱从头训练策略，没有跨样品预训练模型。标准物标定只拟合完整第一壳层，保留其中全部必要路径，不用路径 PPO 删除结构配位贡献。

## 安装与检查

在解压后的 `RLEF` 目录中，使用 Python 3.11–3.13：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
rlef --version
rlef --check-install
```

版本输出为 `RLEF 1.0`。这里安装的是本地源码包，不假定 PyPI 已存在同名软件。Linux/macOS 的环境激活命令是 `source .venv/bin/activate`。

图默认使用 Arial；缺少 Arial 时会明确报错，可以安装该字体，或显式使用 `--font-family "DejaVu Sans"`。CUDA 运行需要先安装匹配显卡和驱动的 PyTorch，再使用 `--device cuda`。FEFF、Larch 最终拟合和文件处理仍有 CPU 工作，并非所有步骤都运行在 GPU 上。

## 推荐的两步法

每个样品子文件夹放一条 `.csv`/`.txt` 光谱和一个 `.cif`：

```text
data/cohort/
  standard/   spectrum.csv, structure.cif
  sample_a/   spectrum.csv, structure.cif
  sample_b/   spectrum.csv, structure.cif
```

```bash
rlef --batch data/cohort --two-step --reference data/cohort/standard --outdir outputs/cohort --workers 1
```

先固定标准物结构配位数和位点权重，标定一个全局 S₀²，再固定该值拟合其余样品。同散射元素共享标准物的 ΔE₀，ΔR 和 σ² 逐路径独立。S₀² 只转移到相同吸收元素与吸收边的任务；标定失败不会用假设 S₀² 顶替。

也可以调用 `rlef.fit()`、`rlef.calibrate_s02()`、`rlef.fit_two_step()`、`rlef.fit_templates()`。后者用于明确提供配位元素和结构模板的情况。Python 的两步法默认 `in_place=True`，若希望输入目录保持整洁，显式设置 `in_place=False` 并指定新的 `output_dir`。

## 输出与解释

重点查看 `report.html`、`result.json`、`path_parameters.csv`、`feffit_report.txt` 和批量 `index.html`。状态包括 `accepted`、`review`、`indeterminate`、`failed`；完成计算不等于参数可信。低残差也不能证明真实结构已被恢复。

当前 σ² 默认范围为 0.003–0.020 Å²，并实施同吸收位点第二壳的下界约束。这是软件中的研究先验，不应表述为对所有 EXAFS 材料和温度都成立的理论限制。后续样品误差是在固定 S₀² 条件下的误差；标定误差单独保存，没有自动完成全部误差传播。

本仓库不包含之前的全套实验数据、远程登录信息、FEFF 缓存和论文测评结果，也不把研究项目的 Q/M 评分宣称为软件内置通用标准。示例中的合成信号仅用于文件和流程演示。

## 发布信息

版本号统一为 **1.0**，Python 包名和命令为 `rlef`，仓库名建议为 `RLEF`。作者为 **Longfei Hu**，许可证为 **MIT**。`CITATION.cff` 可供 GitHub 显示软件引用信息。

验证细节与限制见 [docs/validation.md](docs/validation.md)。
