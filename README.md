---
title: SEED EEG Emotion Studio
sdk: docker
app_port: 7860
colorFrom: blue
colorTo: orange
---

# SEED EEG Emotion Studio

面向演示、教学与分享的 SEED EEG 情绪可视化项目。

这个仓库把以下流程串在了一起：

- 摄像头表情识别
- 情绪标签映射到 EEG 情绪类别
- 基于训练后 CNN 结果的脑电可视化信号展示
- 3D 脑模型、脑区热点、电极标签与介绍联动

当前主前端位于 `server/static/emotion-studio/`，首页默认展示：

- 摄像头区域
- 情绪识别标签
- 情绪到 EEG 的映射流程
- 3D 脑模型与脑区标签
- 电极标签与就地介绍卡片

## 主要功能

- `FastAPI` 后端，提供脑状态、情绪说明、topomap 等接口
- `BrainBrowser` 3D 脑模型渲染
- `face-api.js` 摄像头表情识别
- EEG 脑区热度与情绪说明联动
- 标签跟随脑模型旋转，避免旋转后错位
- 面板内悬浮介绍卡片，尽量不依赖页面滚动

## 仓库结构

- `server/app.py`
  FastAPI 入口，提供页面和 API
- `server/static/emotion-studio/`
  当前产品化前端
- `server/brainbrowser_support.py`
  BrainBrowser 资源生成与强度文件导出
- `models/`
  CNN backbone、channel encoder、topomap 相关逻辑
- `data/`
  数据下载与预处理脚本
- `train.py`
  LOSO 训练入口
- `evaluate.py`
  评估与汇总
- `inference_demo.py`
  单条 trial 推理示例

## 本地快速开始

### 1. 克隆

项目内部 Python 包名固定为 `hw_cnn_eeg_emotion`，本地最省事的方式是这样克隆：

```bash
git clone https://github.com/Cherry-Jam1010/SEED-EEG-psy.git hw_cnn_eeg_emotion
```

### 2. 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r hw_cnn_eeg_emotion\requirements.txt
```

### 3. 启动服务

在 `hw_cnn_eeg_emotion` 的上一级目录执行：

```bash
uvicorn hw_cnn_eeg_emotion.server.app:app --host 127.0.0.1 --port 8142
```

打开：

```text
http://127.0.0.1:8142/
```

## Hugging Face 分享

这个项目可以上传到 Hugging Face，并且更推荐使用 `Docker Space` 方式分享。

原因：

- 当前项目的包导入路径依赖 `hw_cnn_eeg_emotion`
- Docker 可以固定运行目录和启动命令
- 更容易保留 FastAPI 后端、静态资源、3D 脑模型与摄像头前端

这个仓库已经补好了 Hugging Face 所需的关键配置：

- `README.md` 顶部 Space 元数据
- `Dockerfile`
- `.dockerignore`

### 推荐上传步骤

1. 在 Hugging Face 创建一个新的 `Space`
2. 选择 `Docker`
3. 把当前仓库内容推到该 Space 仓库，或者在网页端导入
4. 等待构建完成
5. 构建成功后，直接把 Space 链接分享给别人

### 这个分享版会包含什么

- 前端情绪演示页
- FastAPI 接口
- 3D 脑模型显示
- 脑区热点与电极标签
- 已生成的 `topomaps.json`

### 这个分享版不会默认携带什么

- 大体积训练权重
- 本地完整特征缓存
- 训练日志和实验中间产物

这意味着它更偏向“可在线演示与教学分享”，而不是“完整复现实验环境”。

## 分享给别人时的几种方式

### 1. 直接发 GitHub 仓库

适合对方需要看代码、继续开发、自己本地运行。

### 2. 直接发 Hugging Face Space 链接

适合对方只需要在线打开演示，不想装环境。

### 3. GitHub + Hugging Face 一起发

这是最推荐的方式：

- GitHub 看源码
- Hugging Face 看效果

## 数据与模型说明

仓库默认优先寻找本地这些资源：

- `artifacts/seed_vii/feature_cache/de/manifest.csv`
- `artifacts/models/loso_cnn/subject_*/best_model.pt`

如果这些资源存在：

- 后端优先使用真实缓存特征和 checkpoint
- 前端可显示真实推理结果

如果这些资源不存在：

- 系统仍可使用现有 topomap 与演示模式
- 页面仍能作为分享版前端运行

## 当前首页入口

```text
/static/emotion-studio/index.html
```

## 备注

如果你后续准备把它正式长期托管到 Hugging Face，我建议下一步再补两项：

- 更轻量的演示数据包整理
- 一份单独的 `DEPLOY_HF.md`
