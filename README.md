# SEED EEG Psychology Demo

一个面向演示和教学的 SEED EEG 情绪可视化项目。

这个仓库把几件事情串在了一起：

- 摄像头面部情绪识别
- 情绪标签到 EEG 标签的映射
- 基于训练后 CNN / 演示数据的脑电热度可视化
- 3D 脑模型、脑区热点、电极标签与说明联动

当前前端主界面是 `emotion-studio`，默认会展示：

- 摄像头面板
- 情绪映射流程
- 3D 脑模型或 2D 脑图降级方案
- 电极标签和脑区说明
- EEG 后端状态与情绪分布

## 主要功能

- `FastAPI` 后端，提供脑状态、情绪说明、topomap 等接口
- `BrainBrowser` 3D 脑模型渲染
- `face-api.js` 摄像头表情识别
- EEG 情绪热度图和脑区激活说明
- 没有稳定摄像头结果时，自动退回 EEG / demo 驱动
- 当前后端支持随机抽样 trial，前端不会一直固定在 `S1/T1`

## 仓库结构

- `server/app.py`
  FastAPI 入口，提供页面和 API
- `server/static/emotion-studio/`
  当前主前端
- `server/brainbrowser_support.py`
  BrainBrowser 资源生成和强度文件导出
- `models/`
  CNN backbone、channel encoder、topomap 相关逻辑
- `data/`
  数据下载与预处理脚本
- `train.py`
  LOSO 训练入口
- `evaluate.py`
  评估与混淆矩阵聚合
- `inference_demo.py`
  单条 trial 推理示例
- `generate_psychology_topomaps.py`
  生成演示用 topomap 数据

## 快速开始

### 1. 克隆方式

这个项目的 Python 包名固定为 `hw_cnn_eeg_emotion`，所以最省事的方式是直接按这个目录名克隆：

```bash
git clone https://github.com/Cherry-Jam1010/SEED-EEG-psy.git hw_cnn_eeg_emotion
```

然后进入它的上一级目录运行，不要直接在仓库目录内部用 `python -m hw_cnn_eeg_emotion...`。

### 2. 安装依赖

Windows 示例：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r hw_cnn_eeg_emotion\requirements.txt
```

### 3. 生成演示用 topomap

如果你没有本地完整 EEG 缓存数据，先生成一份演示用 topomap：

```bash
python -m hw_cnn_eeg_emotion.generate_psychology_topomaps
```

这一步会在 `artifacts/topomaps/` 下生成 `topomaps.json` 和对应图片。

### 4. 启动服务

在 `hw_cnn_eeg_emotion` 的上一级目录执行：

```bash
uvicorn hw_cnn_eeg_emotion.server.app:app --host 127.0.0.1 --port 8142
```

打开：

```text
http://127.0.0.1:8142/
```

## 训练与推理

### 预处理缓存数据

```bash
python -m hw_cnn_eeg_emotion.data.preprocess
```

### LOSO 训练

```bash
python -m hw_cnn_eeg_emotion.train
```

小规模 smoke run：

```bash
python -m hw_cnn_eeg_emotion.train --subjects 1 2 3 --epochs 3
```

### 聚合评估

```bash
python -m hw_cnn_eeg_emotion.evaluate
```

### 单条 trial 推理

```bash
python -m hw_cnn_eeg_emotion.inference_demo --subject-id 1 --trial-id 1
```

## 数据与模型说明

项目默认会寻找这些本地资源：

- `artifacts/seed_vii/feature_cache/de/manifest.csv`
- `artifacts/models/loso_cnn/subject_*/best_model.pt`

如果这些资源存在：

- 后端会优先使用真实缓存特征和 checkpoint
- 前端会显示真实推理结果

如果这些资源不存在：

- 你仍然可以先生成 `artifacts/topomaps/topomaps.json`
- 页面可以作为演示前端运行
- 但它不等同于完整的真实训练复现

## 当前公开仓库里包含什么

为了方便分享，这个公开仓库保留了：

- 核心源码
- 主前端页面
- FastAPI 服务
- BrainBrowser 运行所需的最小资源

当前没有一起上传的大文件和本地环境产物包括：

- 训练缓存
- 模型权重
- 临时截图
- `__pycache__`
- 参考项目目录

这意味着：

- 别人可以读代码、改前端、跑基础演示
- 但如果要完整复现实验，需要你额外提供本地数据或训练产物

## 常见问题

### 为什么按 README 跑却 import 失败？

最常见原因是仓库目录名不是 `hw_cnn_eeg_emotion`，或者你在仓库目录内部而不是上一级目录运行了 `python -m ...`。

### 为什么页面能打开，但不是完整真实 EEG 推理？

因为当前仓库默认不包含完整特征缓存和 checkpoint。它更偏向“教学演示仓库”，不是“全数据打包仓库”。

### 为什么看到的是随机样本位置？

当前 `/api/brain_state` 默认启用了随机抽样，这样前端展示不会一直卡在同一个 `subject / trial`。

## 推荐分享方式

如果你要把项目发给别人，推荐顺序是：

1. 直接发 GitHub 仓库链接
2. 在 README 里附上运行步骤
3. 如果对方只想看效果，再补一个在线演示地址或录屏

如果后续要进一步分享，我建议再补这几样：

- 一份更完整的环境安装说明
- 一份数据准备说明
- 一个 `Dockerfile`
- 一个 GitHub Release

## 备注

当前主页面入口已经指向：

```text
/static/emotion-studio/index.html
```

如果你在本地继续开发前端，优先看这几个文件：

- `server/static/emotion-studio/index.html`
- `server/static/emotion-studio/styles.css`
- `server/static/emotion-studio/app.js`
