#!/usr/bin/env python3
"""Magenta Fluid Studio — FastAPI + WebSocket Real-Time Audio Streaming Server.

Runs in WSL2 Ubuntu (using ~/.venvs/magenta-rt) and serves the Fluid Studio desktop UI
to Windows on http://127.0.0.1:7868.

Key design guarantees:
- Zero GPU VRAM allocated on startup or in `demo` preview mode (safe while training).
- Lazy-loads `MagentaRTJax(size="mrt3_base")` only when `mrt3` engine mode starts streaming.
- Streams continuous 48kHz stereo PCM16 chunks over WebSocket `/ws/stream` to browser
  Web Audio API for glitch-free Windows audio output + real AnalyserNode waveforms.
- Supports live mid-stream Prompt / Role / Energy updates and optional OpenAI-compatible
  LLM DJ natural-language translation.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import pathlib
import struct
import threading
import time
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from director import MusicDirector, rule_based_direct

BASE_DIR = pathlib.Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CONFIG_FILE = BASE_DIR / "studio_config.json"
CKPT_BF16_FILE = BASE_DIR / "magenta-rt-v3" / "checkpoints" / "mrt3_base_bf16.safetensors"
CKPT_FILE = BASE_DIR / "magenta-rt-v3" / "checkpoints" / "mrt3_base.safetensors"
JAX_CACHE_DIR = pathlib.Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", str(BASE_DIR / ".cache" / "jax")))

os.environ.setdefault("MAGENTA_HOME", str(BASE_DIR))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(JAX_CACHE_DIR))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.5")
JAX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 48000
FRAME_RATE = 25
FRAME_SAMPLES = SAMPLE_RATE // FRAME_RATE  # 1920 samples = 40ms
CHUNK_FRAMES = 5  # 200ms per WebSocket audio packet (9600 stereo samples)

app = FastAPI(title="Magenta Fluid Studio")


# ---------------------------------------------------------------------------
# Persistent Configuration (LLM DJ + Engine Mode)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "engine_mode": "mrt3",  # "mrt3" or "demo"
    "dj_mode": "local_minicpm",  # "local_minicpm" | "api" | "rules"
    "llm_enabled": False,
    "llm_base_url": "https://api.deepseek.com/v1",
    "llm_model": "deepseek-chat",
    "llm_api_key": "",
}


def load_config() -> dict[str, Any]:
    cfg = DEFAULT_CONFIG.copy()
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update({k: data[k] for k in DEFAULT_CONFIG if k in data})
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_FILE.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


_CONFIG = load_config()


# ---------------------------------------------------------------------------
# Live Shared Playback Control State
# ---------------------------------------------------------------------------

class LiveState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.engine_mode: str = _CONFIG.get("engine_mode", "mrt3")
        self.title: str = "Echoes of Deep Sea · 潮汐流光"
        self.prompt: str = "shimmering crystal synth pads, gentle Rhodes electric piano, airy melodic ambient, 96 bpm"
        self.stems: dict[str, bool] = {"bass": True, "drums": True, "other": True}
        self.energy: float = 0.78
        self.temperature: float = 1.0
        self.top_k: int = 30
        self.cfg_style: float = 1.4
        self.cfg_role: float = 3.6
        self.mood_key: str = "deepsea"
        self.prompt_version: int = 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "engine_mode": self.engine_mode,
                "title": self.title,
                "prompt": self.prompt,
                "stems": dict(self.stems),
                "energy": self.energy,
                "temperature": self.temperature,
                "top_k": self.top_k,
                "cfg_style": self.cfg_style,
                "cfg_role": self.cfg_role,
                "mood_key": self.mood_key,
                "prompt_version": self.prompt_version,
            }

    def update(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if "engine_mode" in kwargs and kwargs["engine_mode"] in ("mrt3", "demo"):
                self.engine_mode = kwargs["engine_mode"]
            if "title" in kwargs and isinstance(kwargs["title"], str) and kwargs["title"].strip():
                self.title = kwargs["title"].strip()[:120]
            if "prompt" in kwargs and isinstance(kwargs["prompt"], str) and kwargs["prompt"].strip():
                new_p = kwargs["prompt"].strip()[:400]
                if new_p != self.prompt:
                    self.prompt = new_p
                    self.prompt_version += 1
            if "mood_key" in kwargs and isinstance(kwargs["mood_key"], str):
                self.mood_key = kwargs["mood_key"][:32]
            if "stems" in kwargs and isinstance(kwargs["stems"], dict):
                for k in ("bass", "drums", "other"):
                    if k in kwargs["stems"]:
                        self.stems[k] = bool(kwargs["stems"][k])
            if "energy" in kwargs and kwargs["energy"] is not None:
                self.energy = max(0.2, min(1.0, float(kwargs["energy"])))
            if "temperature" in kwargs and kwargs["temperature"] is not None:
                self.temperature = max(0.1, min(2.0, float(kwargs["temperature"])))
            if "top_k" in kwargs and kwargs["top_k"] is not None:
                self.top_k = max(1, min(100, int(kwargs["top_k"])))
            if "cfg_style" in kwargs and kwargs["cfg_style"] is not None:
                self.cfg_style = max(-1.0, min(4.0, float(kwargs["cfg_style"])))
            if "cfg_role" in kwargs and kwargs["cfg_role"] is not None:
                self.cfg_role = max(-1.0, min(4.0, float(kwargs["cfg_role"])))
        return self.snapshot()


LIVE = LiveState()


def stems_to_role(stems: dict[str, bool]) -> str | None:
    parts = [k for k in ("bass", "drums", "other") if stems.get(k)]
    if not parts:
        return None
    return "+".join(parts)


# ---------------------------------------------------------------------------
# Lazy MRT3 JAX Streaming Engine (Zero VRAM until first `mrt3` stream)
# ---------------------------------------------------------------------------

class LazyMRT3Engine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mrt = None
        self._loaded = False
        self._loading = False
        self._device_info = "未加载（省显存待机）"
        self._cached_prompt_ver = -1
        self._cached_style_tokens: list[int] | None = None
        self._jit_chunk_fn = None

    @property
    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "loading": self._loading,
            "device": self._device_info,
            "checkpoint_ready": CKPT_BF16_FILE.exists() or CKPT_FILE.exists(),
            "bf16_ready": CKPT_BF16_FILE.exists(),
        }

    def ensure_loaded(self):
        with self._lock:
            if self._loaded and self._mrt is not None:
                return self._mrt
            active_ckpt = CKPT_BF16_FILE if CKPT_BF16_FILE.exists() else CKPT_FILE
            if not active_ckpt.exists():
                raise FileNotFoundError(f"模型权重缺失: {CKPT_FILE}")
            self._loading = True
            try:
                t_all = time.perf_counter()
                import jax
                import jax.numpy as jnp
                from magenta_rt import MagentaRTJax

                jax.config.update("jax_compilation_cache_dir", str(JAX_CACHE_DIR))
                jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
                self._device_info = ", ".join(str(d) for d in jax.devices())

                # Subclass MagentaRTJax to skip its unused single-step fp32 AOT compile
                # (we compile only _jit_init_state + our fused bf16 jax.lax.scan kernel).
                class _FastMRT3(MagentaRTJax):
                    def _compile(self_inner):
                        batch_size = 1
                        input_channel_spec = jax.ShapeDtypeStruct([self_inner._num_channels], jnp.int32)
                        init_rngs = {
                            "params": jax.random.PRNGKey(42),
                            "random": jax.random.PRNGKey(0),
                        }

                        @jax.jit
                        def _init_state(params, constants):
                            return self_inner._sampler.apply(
                                params, batch_size, input_channel_spec,
                                constants=constants, training=False, rngs=init_rngs,
                                method=self_inner._sampler.get_initial_state,
                            )

                        self_inner._jit_init_state = _init_state
                        self_inner._jit_streaming_step = None

                mrt = _FastMRT3(
                    size="mrt3_base",
                    checkpoint=active_ckpt.name,
                    temperature=1.0,
                    top_k=30,
                    cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
                )

                # If fallback fp32 checkpoint was used, cast depthformer weights to bf16 in memory
                params = mrt._params
                if (
                    active_ckpt == CKPT_FILE
                    and isinstance(params, dict)
                    and "params" in params
                    and "depthformer" in params["params"]
                ):
                    new_inner = dict(params["params"])
                    new_inner["depthformer"] = jax.tree.map(
                        lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and x.dtype == jnp.float32 else x,
                        new_inner["depthformer"],
                    )
                    mrt._params = {**params, "params": new_inner}

                # Fuse CHUNK_FRAMES steps into a single jax.lax.scan XLA kernel (zero Python loop overhead)
                # IMPORTANT: Split a fresh PRNG key on EVERY single 40ms step so autoregressive
                # sampling never collapses into a repetitive low-frequency drone/hum!
                sampler = mrt._sampler
                params_key = jax.random.PRNGKey(42)

                @jax.jit
                def _run_chunk(p, block, constants, state, rng_key):
                    def body(carry, _):
                        st, key = carry
                        key, step_key = jax.random.split(key)
                        out, next_state, _ = sampler.apply(
                            p, x=block, state=st, constants=constants,
                            training=False, rngs={"params": params_key, "random": step_key},
                            method=sampler.step_with_emits,
                        )
                        return (next_state, key), out.values[0]

                    (final_state, final_key), outs = jax.lax.scan(
                        body, (state, rng_key), None, length=CHUNK_FRAMES
                    )
                    return outs.reshape(-1, outs.shape[-1]), final_state, final_key

                # Warmup compile _run_chunk (reads from JAX persistent XLA cache in ~1-2s on subsequent launches!)
                dummy_cond = {}
                for cfg in mrt._model.input_configs:
                    dummy_cond[cfg.key] = [-1] * cfg.rvq_truncation_level
                d_block, d_const = mrt._build_conditioning(dummy_cond)
                w_state = mrt._jit_init_state(mrt._params, {})
                w_key = jax.random.PRNGKey(int(time.time()) & 0x7FFFFFFF)
                _, w_state, w_key = _run_chunk(mrt._params, d_block, d_const, w_state, w_key)
                w_out, _, _ = _run_chunk(mrt._params, d_block, d_const, w_state, w_key)
                jax.block_until_ready(w_out)

                self._jit_chunk_fn = _run_chunk
                self._mrt = mrt
                self._loaded = True
                print(f"[INFO] MRT3 ready ({active_ckpt.name}) in {time.perf_counter() - t_all:.1f}s")
                return self._mrt
            finally:
                self._loading = False

    def init_stream_state(self):
        import jax
        from scipy.signal import butter, lfilter_zi
        mrt = self.ensure_loaded()
        init_st = mrt._jit_init_state(mrt._params, {})
        init_key = jax.random.PRNGKey(int(time.time() * 1000) & 0x7FFFFFFF)
        # Continuous 2nd-order 65Hz Butterworth high-pass filter state (stereo)
        # Eliminates 50-60Hz low-frequency hum/drone with ZERO chunk-boundary clicks!
        hp_b, hp_a = butter(2, 65.0 / (SAMPLE_RATE * 0.5), btype="highpass")
        zi_1d = lfilter_zi(hp_b, hp_a) * 0.0
        hp_zi = np.stack([zi_1d, zi_1d], axis=-1).astype(np.float64)
        return (init_st, init_key, hp_b, hp_a, hp_zi)

    def generate_chunk(self, stream_bundle, snap: dict[str, Any], num_frames: int = CHUNK_FRAMES):
        """Generate `CHUNK_FRAMES` (5 frames = 200ms) of 48kHz stereo int16 PCM via fused XLA scan."""
        import jax
        from scipy.signal import lfilter
        from magenta_rt.config import MUSICCOCA, ROLE, ROLE_NAMES

        mrt = self.ensure_loaded()
        stream_state, rng_key, hp_b, hp_a, hp_zi = stream_bundle

        # Re-embed style only when prompt changed
        if self._cached_style_tokens is None or self._cached_prompt_ver != snap["prompt_version"]:
            style_emb = mrt.embed_style(snap["prompt"], use_mapper=True)
            tokens = mrt.tokenize_style(style_emb).tolist()
            self._cached_style_tokens = tokens[:6] + [-1] * 6
            self._cached_prompt_ver = snap["prompt_version"]

        role_name = stems_to_role(snap["stems"])
        # When all 3 stems are enabled, masking role (-1) avoids overly heavy sub-bass forcing
        if role_name == "bass+drums+other" or role_name not in ROLE_NAMES:
            role_tokens = [-1]
            cfg_role = 0.0
        else:
            role_tokens = [ROLE_NAMES.index(role_name)]
            cfg_role = float(snap["cfg_role"])

        temp = float(snap["temperature"])
        cfg_scales = {
            "musiccoca": float(snap["cfg_style"]),
            "audio": 0.0,
            "role": cfg_role,
        }
        cond = {
            MUSICCOCA.key: self._cached_style_tokens,
            ROLE.key: role_tokens,
        }
        block, constants = mrt._build_conditioning(
            cond,
            cfg_scales=cfg_scales,
            temperature=temp,
            top_k=int(snap["top_k"]),
        )

        t0 = time.perf_counter()
        samples, next_state, next_key = self._jit_chunk_fn(
            mrt._params, block, constants, stream_state, rng_key
        )
        pcm_raw = np.asarray(jax.device_get(samples), dtype=np.float64) / 32768.0
        pcm_hp, next_zi = lfilter(hp_b, hp_a, pcm_raw, axis=0, zi=hp_zi)

        pcm_i16 = np.clip(pcm_hp * 32767.0, -32768.0, 32767.0).astype(np.int16)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_step = elapsed_ms / max(CHUNK_FRAMES, 1)
        return pcm_i16, (next_state, next_key, hp_b, hp_a, next_zi), ms_per_step


MRT3_ENGINE = LazyMRT3Engine()
DIRECTOR = MusicDirector()


# ---------------------------------------------------------------------------
# Zero-VRAM Polyphonic Ambient Synth Engine (for Smoke Testing while Training)
# ---------------------------------------------------------------------------

MOOD_CHORDS: dict[str, tuple[float, list[float]]] = {
    "deepsea": (92.0, [130.81, 164.81, 196.00, 246.94, 293.66]),   # Cmaj9
    "aurora":  (78.0, [146.83, 174.61, 220.00, 261.63, 329.63]),   # Dm9
    "cyber":   (122.0, [110.00, 130.81, 164.81, 196.00, 220.00]),  # Am7 driving
    "jazz":    (88.0, [174.61, 220.00, 261.63, 329.63, 392.00]),   # Fmaj9
}


class DemoSynthStreamer:
    """Generates smooth, pleasant 48kHz stereo ambient chords/bass/pulse on CPU (0 VRAM)."""

    def __init__(self) -> None:
        self.sample_pos = 0

    def generate_chunk(self, snap: dict[str, Any], num_frames: int = CHUNK_FRAMES) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        n = num_frames * FRAME_SAMPLES
        t = (self.sample_pos + np.arange(n, dtype=np.float64)) / SAMPLE_RATE
        self.sample_pos += n

        bpm, freqs = MOOD_CHORDS.get(snap.get("mood_key", "deepsea"), MOOD_CHORDS["deepsea"])
        beat_hz = bpm / 60.0
        energy = float(snap.get("energy", 0.78))
        stems = snap.get("stems", {"bass": True, "drums": True, "other": True})

        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)

        # Warm evolving stereo synth pad ("other")
        if stems.get("other", True):
            lfo = 0.65 + 0.35 * np.sin(2.0 * math.pi * (beat_hz * 0.125) * t)
            for idx, f in enumerate(freqs):
                detune_l = f * (1.0 - 0.0018 * (idx + 1))
                detune_r = f * (1.0 + 0.0018 * (idx + 1))
                left += 0.095 * lfo * np.sin(2.0 * math.pi * detune_l * t + idx * 0.7)
                right += 0.095 * lfo * np.sin(2.0 * math.pi * detune_r * t + idx * 1.1)

        # Deep sub-bass pulse ("bass")
        if stems.get("bass", True):
            bass_f = freqs[0] * 0.5
            bass_env = 0.55 + 0.45 * np.sin(2.0 * math.pi * (beat_hz * 0.5) * t)
            sub = 0.24 * bass_env * np.sin(2.0 * math.pi * bass_f * t)
            left += sub
            right += sub

        # Soft rhythmic pulse / brush ("drums")
        if stems.get("drums", True):
            beat_phase = (t * beat_hz) % 1.0
            kick_env = np.exp(-beat_phase * 14.0)
            kick_freq = 55.0 + 65.0 * np.exp(-beat_phase * 28.0)
            kick = 0.22 * kick_env * np.sin(2.0 * math.pi * kick_freq * beat_phase / beat_hz)
            left += kick
            right += kick

        gain = 0.45 + 0.45 * energy
        stereo = np.stack([left * gain, right * gain], axis=-1)
        stereo = np.clip(stereo, -0.95, 0.95)
        pcm_i16 = (stereo * 32767.0).astype(np.int16)
        ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(num_frames, 1)
        return pcm_i16, ms_per_step


# ---------------------------------------------------------------------------
# API Schemas & Routes
# ---------------------------------------------------------------------------

class ControlPayload(BaseModel):
    engine_mode: str | None = None
    title: str | None = None
    prompt: str | None = None
    mood_key: str | None = None
    stems: dict[str, bool] | None = None
    energy: float | None = Field(default=None, ge=0.2, le=1.0)
    temperature: float | None = Field(default=None, ge=0.1, le=2.0)
    top_k: int | None = Field(default=None, ge=1, le=100)
    cfg_style: float | None = Field(default=None, ge=-1.0, le=4.0)
    cfg_role: float | None = Field(default=None, ge=-1.0, le=4.0)


class DjPayload(BaseModel):
    text: str = Field(min_length=1, max_length=300)


class ConfigPayload(BaseModel):
    engine_mode: str | None = None
    dj_mode: str | None = None
    llm_enabled: bool | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


@app.on_event("startup")
async def _startup_preload():
    # Preload MRT3 in background when engine_mode == "mrt3" so playback starts almost instantly.
    # Never touches GPU VRAM when engine_mode == "demo".
    if LIVE.snapshot().get("engine_mode") == "mrt3":
        asyncio.create_task(asyncio.to_thread(MRT3_ENGINE.ensure_loaded))


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
async def api_status():
    return {
        "ok": True,
        "state": LIVE.snapshot(),
        "mrt3": MRT3_ENGINE.status,
        "director": DIRECTOR.status,
        "dj_mode": _CONFIG.get("dj_mode", "local_minicpm"),
        "llm_configured": bool(_CONFIG.get("llm_enabled") and _CONFIG.get("llm_api_key")),
    }


@app.post("/api/control")
async def api_control(payload: ControlPayload):
    data = payload.model_dump(exclude_none=True)
    snap = LIVE.update(**data)
    if "engine_mode" in data:
        _CONFIG["engine_mode"] = snap["engine_mode"]
        save_config(_CONFIG)
    return {"ok": True, "state": snap}


@app.get("/api/config")
async def api_get_config():
    return {
        "engine_mode": _CONFIG.get("engine_mode", "mrt3"),
        "dj_mode": _CONFIG.get("dj_mode", "local_minicpm"),
        "llm_enabled": bool(_CONFIG.get("llm_enabled", False)),
        "llm_base_url": _CONFIG.get("llm_base_url", ""),
        "llm_model": _CONFIG.get("llm_model", ""),
        "api_key_set": bool(_CONFIG.get("llm_api_key")),
        "director": DIRECTOR.status,
    }


@app.post("/api/config")
async def api_save_config(payload: ConfigPayload):
    if payload.engine_mode in ("mrt3", "demo"):
        _CONFIG["engine_mode"] = payload.engine_mode
        LIVE.update(engine_mode=payload.engine_mode)
    if payload.dj_mode in ("local_minicpm", "api", "rules"):
        _CONFIG["dj_mode"] = payload.dj_mode
    if payload.llm_enabled is not None:
        _CONFIG["llm_enabled"] = bool(payload.llm_enabled)
    if payload.llm_base_url is not None:
        _CONFIG["llm_base_url"] = payload.llm_base_url.strip().rstrip("/")
    if payload.llm_model is not None:
        _CONFIG["llm_model"] = payload.llm_model.strip()
    if payload.llm_api_key is not None and payload.llm_api_key.strip():
        _CONFIG["llm_api_key"] = payload.llm_api_key.strip()
    save_config(_CONFIG)
    return {
        "ok": True,
        "engine_mode": _CONFIG["engine_mode"],
        "dj_mode": _CONFIG["dj_mode"],
        "llm_enabled": _CONFIG["llm_enabled"],
        "api_key_set": bool(_CONFIG.get("llm_api_key")),
        "director": DIRECTOR.status,
    }


@app.post("/api/dj")
async def api_dj(payload: DjPayload):
    """Translate natural language into MusicCoCa prompt + stems + poetic verse via MusicDirector."""
    user_text = payload.text.strip()
    current_snap = LIVE.snapshot()
    dj_mode = _CONFIG.get("dj_mode", "local_minicpm")
    result = None
    backend_used = "rules"
    elapsed_ms = 0.0

    if dj_mode == "local_minicpm" and DIRECTOR.status["model_ready"]:
        try:
            result, elapsed_ms = await asyncio.to_thread(
                DIRECTOR.direct_with_minicpm, user_text, current_snap
            )
            backend_used = "minicpm5_cpu"
        except Exception:
            result = None
    elif dj_mode == "api" and _CONFIG.get("llm_api_key") and _CONFIG.get("llm_base_url"):
        try:
            result, elapsed_ms = await DIRECTOR.direct_with_api(
                user_text,
                current_snap,
                _CONFIG["llm_base_url"],
                _CONFIG.get("llm_model") or "deepseek-chat",
                _CONFIG["llm_api_key"],
            )
            backend_used = "external_api"
        except Exception:
            result = None

    if result is None:
        result = rule_based_direct(user_text, current_snap)
        backend_used = "rules"

    snap = LIVE.update(
        mood_key=result.get("mood_key", "deepsea"),
        title=result.get("title", "Fluid Flow"),
        prompt=result["prompt"],
        stems=result.get("stems"),
        temperature=result.get("temperature"),
        cfg_style=result.get("cfg_style"),
    )
    return {
        "ok": True,
        "used_llm": backend_used != "rules",
        "backend": backend_used,
        "elapsed_ms": round(elapsed_ms, 1),
        "dj": result,
        "state": snap,
    }


# ---------------------------------------------------------------------------
# WebSocket Real-Time Audio Stream (`/ws/stream`)
# ---------------------------------------------------------------------------

@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    streaming = False
    stream_task: asyncio.Task | None = None

    async def send_json_safe(obj: dict[str, Any]) -> bool:
        try:
            await ws.send_text(json.dumps(obj, ensure_ascii=False))
            return True
        except Exception:
            return False

    async def stream_loop():
        demo_synth = DemoSynthStreamer()
        mrt_state = None
        last_mode = None
        chunk_duration = CHUNK_FRAMES / FRAME_RATE  # 0.2s
        prefill_chunks = 4  # 800ms cushion against any jitter
        chunk_idx = 0
        pace_origin = None

        while streaming:
            snap = LIVE.snapshot()
            mode = snap["engine_mode"]

            if mode != last_mode:
                last_mode = mode
                chunk_idx = 0
                pace_origin = None
                if mode == "mrt3":
                    await send_json_safe({
                        "type": "status",
                        "phase": "loading",
                        "message": "正在加载 MRT3 到 RTX 5090 并 JIT 编译（首次约 20–40 秒）...",
                    })
                    try:
                        mrt_state = await asyncio.to_thread(MRT3_ENGINE.init_stream_state)
                        await send_json_safe({
                            "type": "status",
                            "phase": "live",
                            "mode": "mrt3",
                            "device": MRT3_ENGINE.status["device"],
                            "message": "MRT3 实时流已连接 (RTX 5090)",
                        })
                    except Exception as exc:
                        await send_json_safe({
                            "type": "error",
                            "message": f"MRT3 加载失败（如显卡正被占用请切回零显存试音模式）: {exc}",
                        })
                        break
                else:
                    await send_json_safe({
                        "type": "status",
                        "phase": "live",
                        "mode": "demo",
                        "message": "零显存试音流运行中（不占用 5090 显存）",
                    })

            if mode == "mrt3":
                pcm_i16, mrt_state, ms_per_step = await asyncio.to_thread(
                    MRT3_ENGINE.generate_chunk, mrt_state, snap, CHUNK_FRAMES
                )
            else:
                pcm_i16, ms_per_step = demo_synth.generate_chunk(snap, CHUNK_FRAMES)

            # Binary packet format: 8-byte header (<f ms_per_step, <I sample_rate) + raw int16 stereo PCM
            header = struct.pack("<fI", float(ms_per_step), SAMPLE_RATE)
            try:
                await ws.send_bytes(header + pcm_i16.tobytes())
            except Exception:
                break

            # Drift-free absolute deadline pacing after initial 4-chunk (800ms) prefill
            chunk_idx += 1
            if chunk_idx == prefill_chunks:
                pace_origin = time.perf_counter()
            elif chunk_idx > prefill_chunks and pace_origin is not None:
                target_time = pace_origin + (chunk_idx - prefill_chunks) * chunk_duration
                now = time.perf_counter()
                if target_time > now:
                    await asyncio.sleep(target_time - now)
                elif now - target_time > 1.0:
                    # Only re-anchor if severely paused/stalled
                    pace_origin = now
                    chunk_idx = prefill_chunks

    try:
        await send_json_safe({"type": "hello", "state": LIVE.snapshot(), "mrt3": MRT3_ENGINE.status})
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")
            if action == "start":
                if not streaming:
                    streaming = True
                    stream_task = asyncio.create_task(stream_loop())
            elif action == "stop":
                streaming = False
                if stream_task is not None:
                    stream_task.cancel()
                    try:
                        await stream_task
                    except asyncio.CancelledError:
                        pass
                    stream_task = None
                await send_json_safe({"type": "status", "phase": "paused", "message": "已暂停"})
            elif action == "ping":
                await send_json_safe({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        streaming = False
        if stream_task is not None:
            stream_task.cancel()


if __name__ == "__main__":
    port = int(os.environ.get("MRT3_PORT", "7868"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
