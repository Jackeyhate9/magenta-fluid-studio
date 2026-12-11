<div align="center">

# Magenta Fluid Studio · 流光视界

**100% Local, Offline, Real-Time AI Desktop Music Player**  
Powered by **Google Magenta RealTime 3 (`mrt3_base`)** on NVIDIA GPU + **OpenBMB MiniCPM5-2B** on CPU

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-3776AB.svg)](https://www.python.org/)
[![JAX CUDA 13](https://img.shields.io/badge/JAX-CUDA_13-76B900.svg)](https://github.com/jax-ml/jax)
[![MiniCPM5](https://img.shields.io/badge/AI_Director-MiniCPM5--2B_(CPU)-orange.svg)](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)

**English** · [简体中文](./README.zh-CN.md)

<br/>

![Magenta Fluid Studio Preview](./docs/preview.png)

</div>

---

## Highlights

- **True Real-Time Endless Instrumental Stream (~2× Real-Time on RTX 5090)**:
  - Runs Google's 2.3B **Magenta RealTime 3** with `bfloat16` Depthformer weights + fused `jax.lax.scan` XLA kernels + persistent XLA compilation cache, achieving **~21 ms/step** (40 ms/step real-time budget) with **0 underruns**.
  - Continuous real-time-thread **Web Audio `AudioWorklet` ring buffer** + stateful 65 Hz Butterworth high-pass filter for zero clicks, zero periodic stutters, and zero low-frequency hum.
- **Built-in Edge AI Music Director (`director.py`, 0 MB GPU VRAM)**:
  - Embeds **OpenBMB `MiniCPM5-2B-Q4_K_M.gguf`** running strictly on **CPU** (`n_gpu_layers=0`) via `llama-cpp-python` with GBNF JSON grammar constraints.
  - Understands natural language requests and multi-turn refinements (e.g., *"I'm sleepy coding, give me upbeat nu-jazz without heavy drums"* → live MusicCoCa prompt + stem roles + temperature/CFG + poetic bilingual mood lines) without stealing a single megabyte of GPU VRAM from Magenta.
- **Native Frameless Windows Desktop App (No Browser Tabs)**:
  - Packaged with `pywebview` + Windows WebView2: draggable title bar, native close/minimize/maximize, Always-On-Top pin button, and automatic WSL2 backend lifecycle management.
  - Full-bleed 60 fps audio-reactive **Fluid Visualizer** (4 modes: `Liquid Ribbon`, `Aurora Silk`, `Vortex Wave`, `Particle Mist`), floating `Desk Float` mini-widget, Discover scene presets, Flow List favorites, and live Stem / Fluid Lab controls.
- **Zero-VRAM Demo Mode**:
  - Switch between `MRT3 (NVIDIA GPU)` and `Demo Synth (0 VRAM CPU)` anytime—even while your GPU is busy training other models.

---

## Hardware & Software Requirements

| Component | Recommended Spec | Notes |
|---|---|---|
| **OS** | Windows 10 / 11 (64-bit) + **WSL2 Ubuntu 24.04** | Windows runs the native desktop shell; WSL2 runs JAX CUDA 13 + MiniCPM5 CPU |
| **GPU** | **NVIDIA RTX 5090 (24 GB)** or ≥ 12 GB VRAM NVIDIA GPU | `mrt3_base_bf16` uses ~8–10 GB VRAM; `Demo` mode uses 0 VRAM |
| **CUDA Driver** | Windows NVIDIA driver with CUDA 13.x WSL2 passthrough | Do **not** install separate Linux GPU drivers inside WSL2 |
| **CPU & RAM** | 8+ core CPU · **16 GB+ RAM (32 GB recommended)** | `MiniCPM5-2B-Q4_K_M` runs on CPU (~1.8 GB RAM, 0 MB VRAM) |
| **Disk Space** | **~7.5 GB** (after `bf16` conversion) / ~15 GB during initial download | Model weights are **not** included in this repo—download them per instructions below |

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Jackeyhate9/magenta-fluid-studio.git
cd magenta-fluid-studio
```

### 2. Set Up Environments

**A. WSL2 Ubuntu backend environment** (Python 3.12 + `magenta-rt[jax]` + `jax[cuda13]` + CPU `llama-cpp-python`):
```bash
# Inside Windows PowerShell (or directly in WSL2 Ubuntu)
wsl -d Ubuntu -- bash "./setup_wsl_env.sh"
# Users in China can enable Tsinghua PyPI mirror:
# wsl -d Ubuntu -- env USE_CN_MIRROR=1 bash "./setup_wsl_env.sh"
```

**B. Windows native desktop shell environment** (`pywebview`, ~5.5 MB):
```powershell
uv venv --python 3.11 ".venv-win"
uv pip install --python ".\.venv-win\Scripts\python.exe" pywebview
```

### 3. Download Model Weights (Required)

> **Important:** Model weights are not stored in this repository. You must download them into the exact folders below (or run our automated helper script).

#### Option A: One-Command Downloader Script

```bash
# Global (huggingface.co)
python scripts/download_models.py

# China mirror (hf-mirror.com)
python scripts/download_models.py --mirror
```

Optional (recommended — cuts startup time by ~2× and saves ~4.4 GB disk space):
```bash
wsl -d Ubuntu -- ~/.venvs/magenta-rt/bin/python scripts/convert_bf16.py
# Then optionally delete magenta-rt-v3/checkpoints/mrt3_base.safetensors
```

#### Option B: Manual Download Placement

Download from:
1. **Google Magenta RealTime 3**: [google/magenta-realtime-3](https://huggingface.co/google/magenta-realtime-3)
2. **OpenBMB MiniCPM5-2B GGUF**: [openbmb/MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)

Place files in this exact directory structure:

```text
magenta-fluid-studio/
├── magenta-rt-v3/
│   ├── checkpoints/
│   │   └── mrt3_base_bf16.safetensors    # (or mrt3_base.safetensors)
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
        └── MiniCPM5-2B-Q4_K_M.gguf       # (~1.49 GB, CPU-only AI Director)
```

### 4. Launch the Desktop Player

Double-click **`启动_流光视界.bat`** (or run `.\.venv-win\Scripts\pythonw.exe desktop_app.py`).

- On startup in `mrt3` mode, the backend automatically preloads in the background and reuses the persistent JAX XLA cache.
- Type any mood or instrument request in the top search bar (Chinese or English) and press `Enter`—the built-in **MiniCPM5-2B** director translates it into live MusicCoCa steering parameters on the very next frame!
- You can also test the independent director module from the CLI:
  ```bash
  wsl -d Ubuntu -- ~/.venvs/magenta-rt/bin/python director.py "rainy midnight coding, warm Rhodes piano, no drums"
  ```

---

## Project Structure

```text
magenta-fluid-studio/
├── 启动_流光视界.bat             # One-click Windows native desktop launcher
├── desktop_app.py                # Frameless pywebview desktop shell + WSL2 lifecycle manager
├── studio_server.py              # FastAPI + WebSocket 48kHz stereo streaming server (JAX bf16 + XLA cache)
├── director.py                   # Independent AI Music Director (MiniCPM5-2B CPU / OpenAI API / Rules)
├── web/index.html                # Offline Fluid Studio UI (AudioWorklet ring buffer + 60fps Canvas FFT)
├── start_fluid_studio.sh         # Portable WSL2 server entrypoint
├── setup_wsl_env.sh              # Portable WSL2 environment installer
├── studio_config.example.json    # Example configuration template
└── scripts/
    ├── download_models.py        # Automated model downloader (Hugging Face & hf-mirror)
    └── convert_bf16.py           # Optional fp32 -> bf16 Depthformer checkpoint converter
```

---

## Licenses & Acknowledgements

- **This project's code**: [Apache License 2.0](./LICENSE)
- **Google Magenta RealTime 3**: Codebase under Apache 2.0; model weights under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) (attribution required when publishing/streaming generated music).
- **OpenBMB MiniCPM5-2B**: Apache 2.0.
