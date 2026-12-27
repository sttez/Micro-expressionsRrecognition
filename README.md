# MAF-BiLSTM · 微表情识别 V3

基于 CASME2-RAW 的五类片段分类。三路输入为对齐灰度人脸、68 点几何运动和 Farneback 光流。V3 支持空间注意力、按帧门控融合、双向时序建模和时间加权。保留 V2 网络用于同协议对照。

**从这里交接**　[优化计划与目标](PLAN.md) · [交付状态、测试与待办](TODO.md)

开发分支为 `feature/v3-multimodal-attention`。独立运行副本与 Git 工作区不会自动同步。更新副本时请保留其本地 `config.ini`。仓库使用相对路径，个人绝对路径只保留在本地。

## 1. 先验证安装

在项目根目录打开 PowerShell。本机已有 microexp 环境，默认 Anaconda 的 Python 缺少 torch。无需重装现有环境。

```powershell
# 在含 main.py 的项目根目录执行
conda activate microexp
python -m unittest discover -s tests -v
python main.py
```

若 PowerShell 未启用 conda，可直接调用解释器，例如 `& "$env:USERPROFILE\.conda\envs\microexp\python.exe" main.py`。独立新环境用 `python -m pip install -r requirements.txt`。本机验证组合为 Python 3.8.20、PyTorch 2.4.1、NumPy 1.24.3、dlib 19.24、PyQt5 5.15.11、Gradio 4.44.1。新环境安装 dlib 可能需要 C++ 工具链。FFmpeg 可选，用于 Web 导出 H.264。

单测使用合成画面和临时权重，能在没有 CASME II 的情况下运行。无有效分类权重时不输出预测。模型基准也不需要真实数据。

```powershell
python -m training.benchmark --device cpu --steps 20
python -m training.benchmark --device cuda --steps 50
```

## 2. 直接使用外部 CASME2-RAW

无需复制原始数据。要使用已有目录，只需在当前运行项目的 `config.ini` 中修改 `[paths]` 下的两个键，其余配置保留。以下路径仅为示例，替换为实际目录。相对路径以项目根目录为基准。

```ini
[paths]
raw_data_dir = D:\Datasets\CASME2-RAW
excel_path = D:\Datasets\CASME2-RAW\CASME2-coding-20140508.xlsx
```

`raw_data_dir` 应直接包含 `sub01` 等受试者目录。标注表优先使用该目录中的 `CASME2-coding-20140508.xlsx`，其次查找唯一的 `CASME2-coding*.xlsx`，没有匹配时才回退到 `excel_path`。命令行显式传入 `--excel` 可覆盖自动选择。人脸定位另需 `utils/shape_predictor_68_face_landmarks.dat`，可通过 `predictor_path` 调整。

**只检查路径**可运行以下命令。它不会生成缓存或启动训练。

```powershell
python -B -c "from pathlib import Path; from core.config import Config; c=Config(); print([(k, c.path('paths', k), Path(c.path('paths', k)).exists()) for k in ('raw_data_dir','excel_path','predictor_path')])"
```

**准备好执行预处理后**，可以使用第 4 节启动器，或单独使用命令行。命令行示例使用独立空目录，避免与启动器缓存混用。

```powershell
python -m preprocessing.prepare --sampling uniform --out data/cache_uniform
```

默认目录结构为 `sub01/<Filename>/img1.jpg` 等，帧文件名以数字结尾。Excel 列名见 [计划](PLAN.md)。默认 T=32、128×128。可选 `--sampling fixed` 或 `--sampling apex`，可传 `--length 16`，每个方案须使用不同的空输出目录。输出为每事件一个 NPZ、manifest.jsonl、rejected.jsonl。拒绝清单包括非目标类、无效时间、找不到片段及对齐失败。中断产生的 manifest.incomplete 不可用于训练。先复核清单和排除原因，切勿把被跳过的事件隐藏在论文中。

## 3. 训练、恢复与比较

下列命令是独立示例，请勿整段执行。本轮只规划 V3，跳过历史 V2 对照命令。

```powershell
$manifest = 'data/cache_uniform/manifest.jsonl'  # 使用启动器时换成日志里的实际清单路径
python -m training.train_v3 --manifest $manifest --protocol group-kfold --folds 5 --epochs 2 --output experiments/dev01
python -m training.train_v3 --manifest $manifest --protocol loso --experiment v2 --output experiments/v2_loso
python -m training.train_v3 --manifest $manifest --protocol loso --experiment v3 --output experiments/v3_loso
python -m training.train_v3 --help
```

- 中断后在**原命令**追加 `--resume`，保持输出目录、清单内容、训练参数和代码版本不变。每折从最后完整轮次继续，完成折读取 result.json。新实验用新目录。
- 默认 30 轮、批量 4、AdamW、学习率 0.0003、权重衰减 0.01、早停 8、seed 42。可选 `--loss weighted-ce` 或 `--loss focal`。CUDA 默认 AMP，可用 `--no-amp`。仅训练折进行随机镜像。
- `--experiment` 可取 v3、v2、roi、no-motion、no-temporal、no-gate、no-spatial、plain、only-gate、only-temporal、only-spatial、image-only、landmark-only、flow-only、no-image、no-landmark、no-flow。
- 每折独立保存 subjects.json、best_model.pth、last.pth、history.csv、curves.png 和 result.json。验证 UF1 选最佳，重载后评估一次。根目录提供 experiment.json、predictions.csv、fold_metrics.csv、per_class.csv、confusion_matrix.csv 以及 metrics.json。
- 汇总 UF1 和 UAR 在全部折外预测上按固定五类宏平均，无定义项记零。仅参与评估的折模型不等于最终部署权重。禁止挑选测试最优折作为最终成绩。

## 4. 本地应用

```powershell
python -m interfaces.desktop.gui_main
python -m interfaces.webapp.gradio_app --open
```

### 启动器两步训练

配置好外部目录后，运行 `python main.py`。修改配置后请重新打开启动器。启动器不会自动开始训练。

1. 点击「1. 数据预处理」。先核对日志中的原始帧目录和情绪编码表。使用 sub01/EP01_01/ 等目录里的数字编号图片，忽略同名 AVI、Cropped 和 ObjectiveClasses 表。右侧显示进度和跳过条数。
2. 出现「预处理完成」后点击「2. 训练模型」。启动器自动使用 data/cache_v3/run_时间戳/ 下最近一次成功的清单进行 V3 LOSO 训练，结果写入 experiments/v3_时间戳/。重启后仍可继续使用该清单。没有新版清单时兼容原 data/cache_v3/manifest.jsonl。

缓存和实验结果都写在运行项目内，原始数据目录只读。切换数据源不会使旧缓存自动失效，训练前应核对日志里的清单路径。

不足 3 名有效受试者时，启动器不会发布新清单。失败或中断后，已有的成功清单仍可用。每次重跑占用额外磁盘空间。只想重新训练时直接点训练按钮即可。

启动器模型选择会保存 selected_path，桌面端也能在当前会话浏览本地权重。未指定权重时递归查找 models/weights 和 experiments 下最近修改的 best_model.pth。请只使用可信来源的权重。旧 V2 裸权重由配置解释类别，必须核实标签顺序与原预处理方式。

Web 默认仅监听本机 127.0.0.1，端口取 config.ini。单事件上传要求已裁剪到起止帧，fixed/apex 需指定相对峰值帧（从 0 开始）。长视频输出滑窗统计、无音轨标注视频、逐帧 CSV。摄像头使用会话窗口。桌面端在后台线程运行并展示概率、关键点、光流、空间与时间权重。

**能力边界**　静态图通过重复帧得到辅助分数。实时滑窗以输入帧序推进，与标注事件采样的时间范围不同。候选运动阈值只用于观察，不代表已检测到微表情。类别分数与注意力图均不能证明心理状态。Web 本地临时视频位于系统临时目录 maf_*，按隐私要求管理。

## 5. 代码入口

| 路径 | 用途 |
|---|---|
| preprocessing/ | 事件采样、缓存、镜像、统一光流 |
| core/detector.py、core/inference.py、core/motion.py | 对齐、权重校验、时序缓存、运动候选 |
| models/maf_bilstm.py、models/microexpression_model.py | V3 和 V2 网络 |
| training/train_v3.py、event_evaluation.py、experiment_state.py | 训练、受试者隔离、断点及汇总 |
| interfaces/insights.py、desktop/、webapp/ | 可视化与双端入口 |
| tests/ | 合成测试、桌面离屏测试、Web 回调 |

旧版 data/prepare_dataset.py、training/trainer.py、training/quick_test.py 和 docs 下的旧训练说明仅供历史参考。正式 V2 对照也统一走 train_v3。不要将原始视频、标注、缓存、权重或本地结果放入 Git。
