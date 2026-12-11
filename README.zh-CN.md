<div align="center">

# 流光视界 · Magenta Fluid Studio

**100% 纯本地离线、真·实时 AI 桌面音乐播放器**  
基于 **Google Magenta RealTime 3 (`mrt3_base`)**（NVIDIA GPU）+ **面壁智能 MiniCPM5-2B** 端侧音乐导演（CPU 0 显存）

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-3776AB.svg)](https://www.python.org/)
[![JAX CUDA 13](https://img.shields.io/badge/JAX-CUDA_13-76B900.svg)](https://github.com/jax-ml/jax)
[![MiniCPM5](https://img.shields.io/badge/AI_导演-MiniCPM5--2B_(CPU)-orange.svg)](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)

[English](./README.md) · **简体中文**

<br/>

![流光视界 · Magenta Fluid Studio 预览](./docs/preview.png)

</div>

---

## 核心特性

- **真·边听边播（RTX 5090 实测约 2 倍于实时速度）**：
  - 将 2.3B `Depthformer` 权重转为 `bfloat16` + 5 帧融合 `jax.lax.scan` XLA 内核 + 持久化 XLA 编译缓存，实测单帧生成约 **21 ms/帧**（远低于 40 ms/帧 实时红线），**0 断流**。
  - 前端采用运行在独立实时音频线程的 **Web Audio `AudioWorklet` 4 秒连续环形缓冲** + 后端 2 阶 65Hz Butterworth 连续高通滤波，消除周期性卡顿、包边界咔嗒声与低频嗡鸣。
- **内置端侧 AI 音乐导演（独立模块 `director.py`，0 显存占用）**：
  - 内置面壁智能 **`MiniCPM5-2B-Q4_K_M.gguf`**，通过 `llama-cpp-python` **纯 CPU 运行**（`n_gpu_layers=0`），完全不与 MRT3 抢占显卡显存。
  - 支持中文自然语言点歌与多轮增量微调（如 *“写代码有点困，来点提神但别太吵的轻爵士”*、*“把鼓点去掉，加点古筝”*），通过 GBNF 严格 JSON 约束实时输出 `MusicCoCa` 英文专业词、声部开关、采样温度与双语意境词幕。
- **Windows 原生无边框桌面播放器（不打开浏览器）**：
  - 基于 `pywebview` + Windows WebView2，支持顶栏拖拽、原生关闭/最小化/最大化、一键窗口置顶，关闭窗口时自动停掉 WSL2 后端并释放端口与显存。
  - 全画幅 60fps 真实 FFT 音频驱动流体视觉（4 种模式：`Liquid Ribbon / Aurora Silk / Vortex Wave / Particle Mist`）、`Desk Float` 悬浮小窗、探索灵感库、我的流光收藏夹、流体实验室与声部混音室。
- **零显存试音模式**：
  - 支持在「偏好设置」中一键切换 `MRT3 (RTX 5090)` 与 `零显存试音流 (CPU)`，显卡在训练其他模型时也能安全体验界面与音频流。

---

## 软硬件配置要求

| 项目 | 最低 / 推荐配置 | 说明 |
|---|---|---|
| **操作系统** | Windows 10 / 11 (64-bit) + **WSL2 Ubuntu 24.04** | Windows 运行原生桌面壳，WSL2 运行 JAX CUDA 13 与 MiniCPM5 导演 |
| **显卡（GPU）** | **NVIDIA RTX 5090 (24 GB)** 或 ≥ 12 GB 显存 NVIDIA 显卡 | `mrt3_base_bf16` 约占 8–10 GB 显存；`Demo` 模式 0 显存 |
| **CUDA 驱动** | Windows NVIDIA 驱动支持 CUDA 13.x WSL2 透传 | **切勿**在 WSL2 内单独安装 Linux 显卡驱动 |
| **处理器与内存** | 8 核及以上 CPU · **16 GB+ 内存（推荐 32 GB）** | `MiniCPM5-2B-Q4_K_M` 纯 CPU 运行，约占 1.8 GB 内存、0 MB 显存 |
| **磁盘空间** | 约 **7.5 GB**（转为 `bf16` 后）/ 首次下载约需 15 GB | 本仓库**不包含模型权重**，需按下方说明自行下载到指定目录 |

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/Jackeyhate9/magenta-fluid-studio.git
cd magenta-fluid-studio
```

### 2. 配置运行环境

**A. WSL2 Ubuntu 后端环境**（Python 3.12 + `magenta-rt[jax]` + `jax[cuda13]` + CPU 版 `llama-cpp-python`）：
```bash
# 国内用户推荐开启清华 PyPI 镜像加速：
wsl -d Ubuntu -- env USE_CN_MIRROR=1 bash "./setup_wsl_env.sh"

# 海外网络可直接运行：
# wsl -d Ubuntu -- bash "./setup_wsl_env.sh"
```

**B. Windows 原生桌面壳环境**（`pywebview`，仅约 5.5 MB）：
```powershell
uv venv --python 3.11 ".venv-win"
uv pip install --python ".\.venv-win\Scripts\python.exe" --default-index https://pypi.tuna.tsinghua.edu.cn/simple pywebview
```

### 3. 下载模型权重到指定位置（必做）

> **注意**：由于模型文件较大且遵循各自开源协议，本仓库不包含模型权重，请按以下任一方式下载到指定目录。

#### 方式一：使用内置脚本一键下载（推荐）

```bash
# 国内镜像加速（hf-mirror.com）
python scripts/download_models.py --mirror

# 官方源（huggingface.co）
python scripts/download_models.py
```

可选（强烈推荐：将 9.03 GB `fp32` 转为 4.63 GB `bf16`，加载提速 ~2 倍且节省一半空间）：
```bash
wsl -d Ubuntu -- ~/.venvs/magenta-rt/bin/python scripts/convert_bf16.py
# 转换完成后可删除 magenta-rt-v3/checkpoints/mrt3_base.safetensors
```

#### 方式二：手动下载并放置到对应路径

模型来源：
1. **Google Magenta RealTime 3**：[google/magenta-realtime-3](https://huggingface.co/google/magenta-realtime-3)（国内镜像：[hf-mirror](https://hf-mirror.com/google/magenta-realtime-3)）
2. **面壁智能 MiniCPM5-2B GGUF**：[openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)（国内镜像：[hf-mirror](https://hf-mirror.com/openbmb/MiniCPM5-2B-GGUF)）

请严格按以下目录结构放置：

```text
magenta-fluid-studio/
├── magenta-rt-v3/
│   ├── checkpoints/
│   │   └── mrt3_base_bf16.safetensors    # （或原版 mrt3_base.safetensors）
│   └── resources/
│       ├── musiccoca/
│       │   ├── audio_preprocessor.tflite
│       │   ├── mapper.tflite
│       │   ├── music_encoder.tflite
│       │   ├── pretrained_vector_quantizer.tflite
│       │   ├── spm.model
│       │   └── text_encoder.tflite
│       └── spectrostream/
│           ├── decoder.safetensors
│           ├── encoder.safetensors
│           └── quantizer.safetensors
└── models/
    └── minicpm/
        └── MiniCPM5-2B-Q4_K_M.gguf       # （约 1.49 GB，纯 CPU 端侧 AI 导演）
```

### 4. 一键启动桌面播放器

直接双击 **`启动_流光视界.bat`** 即可弹出独立无边框桌面窗口：
- 处于 `mrt3` 模式时，打开窗口后后端会在后台自动静默预加载并复用 XLA 持久化缓存；
- 在顶部输入框直接输入中文（如 *“来一首雨夜古筝禅意纯音乐，不要鼓点”*）回车，内置 `MiniCPM5-2B` 导演会在下一帧无缝切换风格与声部；
- 也可命令行单独测试导演模块：
  ```bash
  wsl -d Ubuntu -- ~/.venvs/magenta-rt/bin/python director.py "写代码有点困，来点提神但别太吵的轻爵士"
  ```

---

## 常见问题

- **支持唱带歌词的人声吗？**  
  Magenta RealTime 3 以**纯器乐**为主，偶尔会带出无歌词的哼唱/和声垫音，不支持像 Suno 那样唱完整歌词；非常适合做桌面专注 BGM、伴奏乐队与直播背景音。
- **如何接入 OBS 直播？**  
  播放器音频通过 Windows 默认音频设备输出，在 OBS 中添加「应用程序音频捕获」选中本窗口（或配合 VB-Cable 虚拟声卡）即可独立控轨推流。
- **开源协议说明**  
  本项目代码采用 [Apache 2.0](./LICENSE)；Google Magenta RealTime 3 权重遵循 CC-BY 4.0（公开直播或发布作品建议署名 Google Magenta RealTime 3）；MiniCPM5-2B 遵循 OpenBMB Apache 2.0。
