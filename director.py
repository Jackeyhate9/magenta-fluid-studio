#!/usr/bin/env python3
"""Independent AI Music Director Module (OpenBMB MiniCPM5-2B CPU + API + Rules).

Translates natural-language Chinese/English user requests (including multi-turn
refinements like "太吵了，把鼓去掉，加点古筝") into structured MusicCoCa prompts,
stem roles, sampling parameters, and poetic bilingual mood verses for Magenta RealTime 3.

Design guarantees:
- Runs MiniCPM5-2B-Q4_K_M strictly on CPU (`n_gpu_layers=0`) -> 0 MB GPU VRAM used,
  so RTX 5090 stays 100% dedicated to real-time Magenta audio synthesis.
- Lazy-loaded on first request (or via `preload()`).
- Can be used standalone via CLI: `python director.py "写代码有点困，来点提神但别太吵的"`
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
from typing import Any

import httpx

BASE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_GGUF_PATH = BASE_DIR / "models" / "minicpm" / "MiniCPM5-2B-Q4_K_M.gguf"

VALID_MOODS = ("deepsea", "aurora", "cyber", "jazz")

SYSTEM_PROMPT = """你是「流光视界」本地实时 AI 音乐播放器的音乐导演（底层是 Google Magenta RealTime 纯器乐流式模型）。
你的任务：根据用户的自然语言需求（以及当前正在播放的上下文，支持“再慢一点/去掉鼓点/加点古筝”这类增量微调），输出严格合法的 JSON，不要输出任何额外解释或 Markdown 之外的废话。

JSON 格式要求：
{
  "mood_key": "deepsea" | "aurora" | "cyber" | "jazz",
  "title": "简短中英双语标题，如 Guzheng Zen · 古筝禅意",
  "prompt": "给 MusicCoCa 的英文纯器乐专业提示词，包含乐器、曲风、氛围和 BPM，例如 traditional Chinese guzheng, serene bamboo flute, soft ambient pad, 76 bpm（注意：不要写人声歌词，只写器乐与氛围）",
  "stems": {"bass": true/false, "drums": true/false, "other": true/false},
  "temperature": 0.7 到 1.3 之间的浮点数,
  "cfg_style": 1.0 到 2.4 之间的浮点数,
  "poem1": "中文诗意短句1（不超过16字）",
  "en1": "// 英文意译1",
  "poem2": "中文诗意短句2（不超过16字）",
  "en2": "// 英文意译2"
}"""


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Strip optional reasoning tags / markdown fences and parse the first JSON object."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{") and p.endswith("}"):
                cleaned = p
                break
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_result(raw: dict[str, Any], fallback_text: str) -> dict[str, Any]:
    mood = str(raw.get("mood_key", "deepsea")).lower().strip()
    if mood not in VALID_MOODS:
        mood = "deepsea"

    prompt = str(raw.get("prompt", "")).strip()
    if not prompt:
        prompt = f"atmospheric instrumental music inspired by {fallback_text}, warm stereo mix, 94 bpm"

    raw_stems = raw.get("stems") if isinstance(raw.get("stems"), dict) else {}
    stems = {
        "bass": bool(raw_stems.get("bass", True)),
        "drums": bool(raw_stems.get("drums", True)),
        "other": bool(raw_stems.get("other", True)),
    }
    if not any(stems.values()):
        stems["other"] = True

    try:
        temperature = max(0.5, min(1.6, float(raw.get("temperature", 1.0))))
    except Exception:
        temperature = 1.0
    try:
        cfg_style = max(0.6, min(3.0, float(raw.get("cfg_style", 1.4))))
    except Exception:
        cfg_style = 1.4

    return {
        "mood_key": mood,
        "title": str(raw.get("title") or f"Fluid Flow · {fallback_text[:10]}").strip()[:80],
        "prompt": prompt[:360],
        "stems": stems,
        "temperature": round(temperature, 2),
        "cfg_style": round(cfg_style, 1),
        "poem1": str(raw.get("poem1") or f"为「{fallback_text[:12]}」调制的声景正在流淌...").strip()[:48],
        "en1": str(raw.get("en1") or "// Sculpting your live instrumental soundscape...").strip()[:80],
        "poem2": str(raw.get("poem2") or "光影与旋律交织，随心境自然生长。").strip()[:48],
        "en2": str(raw.get("en2") or "// Harmonies evolve organically with every bar.").strip()[:80],
    }


def rule_based_direct(text: str, current_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Zero-latency deterministic fallback director."""
    t = text.strip()
    cur_stems = dict((current_state or {}).get("stems") or {"bass": True, "drums": True, "other": True})

    if any(k in t for k in ("去掉鼓", "无鼓", "不要鼓", "没鼓")):
        cur_stems["drums"] = False
    if any(k in t for k in ("加鼓", "要鼓点", "节奏强")):
        cur_stems["drums"] = True
    if any(k in t for k in ("去掉贝斯", "无贝斯", "不要低音")):
        cur_stems["bass"] = False

    if any(k in t for k in ("古筝", "琵琶", "笛子", "国风", "禅", "东方")):
        return {
            "mood_key": "aurora",
            "title": f"Eastern Silk · {t[:10]}",
            "prompt": "traditional Chinese guzheng, delicate bamboo flute, serene pentatonic melody, warm ambient pad, 76 bpm",
            "stems": {"bass": False, "drums": False, "other": True},
            "temperature": 0.95,
            "cfg_style": 1.8,
            "poem1": "弦音如水落青石，竹影摇曳夜色...",
            "en1": "// Guzheng strings ripple softly across quiet waters...",
            "poem2": "一曲东方清韵，让思绪缓缓沉静。",
            "en2": "// Serene pentatonic melodies calm the midnight air.",
        }
    if any(k in t for k in ("赛博", "燃", "战斗", "boss", "Boss", "电音", "快", "游戏")):
        return {
            "mood_key": "cyber",
            "title": f"Neon Pulse · {t[:10]}",
            "prompt": "high-energy cyberpunk synthwave, driving analog arpeggio, punchy kick, deep synth bass, 124 bpm",
            "stems": cur_stems,
            "temperature": 1.05,
            "cfg_style": 1.6,
            "poem1": "脉冲点亮霓虹夜空，鼓点随心跳加速...",
            "en1": "// Pulses ignite the neon sky as rhythm locks in...",
            "poem2": "合成器与低音交织，进入沉浸专注模式。",
            "en2": "// Analog synths and sub bass fuel your momentum.",
        }
    if any(k in t for k in ("爵士", "咖啡", "雨", "困", "提神", "写代码", "工作")):
        return {
            "mood_key": "jazz",
            "title": f"Velvet Groove · {t[:10]}",
            "prompt": "crisp warm nu-jazz, glowing Rhodes electric piano, light brushed drums, groovy upright bass, 102 bpm",
            "stems": cur_stems,
            "temperature": 1.0,
            "cfg_style": 1.5,
            "poem1": "电钢和弦轻落桌面，提神却不喧闹...",
            "en1": "// Warm Rhodes chords lift the midnight haze...",
            "poem2": "在轻快刷鼓的律动里，思路悄然流动。",
            "en2": "// Crisp brushed grooves keep ideas flowing smoothly.",
        }
    if any(k in t for k in ("睡", "助眠", "安静", "空灵", "极光", "放松")):
        return {
            "mood_key": "aurora",
            "title": f"Aurora Drift · {t[:10]}",
            "prompt": "ethereal ambient pads, soft felt piano, gentle warm reverb, calm nocturnal atmosphere, 70 bpm",
            "stems": {"bass": True, "drums": False, "other": True},
            "temperature": 0.9,
            "cfg_style": 1.5,
            "poem1": "极光掠过静谧夜色，世界缓缓降速...",
            "en1": "// Soft aurora pads wash over the quiet night...",
            "poem2": "轻柔泛音包裹呼吸，陪你松弛下来。",
            "en2": "// Gentle overtones wrap the room in stillness.",
        }
    return {
        "mood_key": "deepsea",
        "title": f"Fluid Flow · {t[:10]}",
        "prompt": f"atmospheric liquid instrumental synth, lush harmonic pads, warm bass, inspired by {t}, 94 bpm",
        "stems": cur_stems,
        "temperature": 1.0,
        "cfg_style": 1.4,
        "poem1": f"为「{t[:12]}」调制的实时声景正在流动...",
        "en1": "// Sculpting a live instrumental soundscape in real time...",
        "poem2": "潮汐与光影交错，旋律随情绪自然生长。",
        "en2": "// Harmonies evolve organically with every passing bar.",
    }


class MusicDirector:
    """Manages local CPU MiniCPM5-2B GGUF inference + optional OpenAI API + rules fallback."""

    def __init__(self, model_path: pathlib.Path | str = DEFAULT_GGUF_PATH) -> None:
        self.model_path = pathlib.Path(model_path)
        self._lock = threading.Lock()
        self._llm = None
        self._loaded = False
        self._load_error: str | None = None

    @property
    def status(self) -> dict[str, Any]:
        exists = self.model_path.exists()
        size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 1) if exists else 0.0
        return {
            "model_name": self.model_path.name,
            "model_ready": exists,
            "model_size_mb": size_mb,
            "loaded": self._loaded,
            "device": "CPU (0 VRAM)",
            "error": self._load_error,
        }

    def ensure_loaded(self):
        with self._lock:
            if self._loaded and self._llm is not None:
                return self._llm
            if not self.model_path.exists():
                self._load_error = f"未找到模型文件: {self.model_path}"
                raise FileNotFoundError(self._load_error)
            try:
                from llama_cpp import Llama

                threads = max(4, min(8, (os.cpu_count() or 8) // 2))
                self._llm = Llama(
                    model_path=str(self.model_path),
                    n_gpu_layers=0,  # Strictly CPU-only -> 0 MB VRAM!
                    n_ctx=2048,
                    n_threads=threads,
                    verbose=False,
                )
                self._loaded = True
                self._load_error = None
                return self._llm
            except Exception as exc:
                self._load_error = str(exc)
                raise

    def _build_user_message(self, user_text: str, current_state: dict[str, Any] | None) -> str:
        if not current_state:
            return f"用户需求：{user_text}\n请直接输出 JSON："
        cur_prompt = current_state.get("prompt", "")
        cur_stems = current_state.get("stems", {})
        return (
            f"当前正在播放的风格词：{cur_prompt}\n"
            f"当前声部开关：{json.dumps(cur_stems, ensure_ascii=False)}\n"
            f"用户新指令：{user_text}\n"
            "如果用户是在当前基础上微调（如加减乐器/变快变慢/更安静），请保留核心曲风并增量调整；"
            "如果用户换了全新场景，请重新设计。请直接输出 JSON："
        )

    def direct_with_minicpm(
        self, user_text: str, current_state: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        llm = self.ensure_loaded()
        user_msg = self._build_user_message(user_text, current_state)
        with self._lock:
            resp = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT + "\n/no_think"},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0.45,
                top_p=0.9,
                max_tokens=320,
            )
        raw_content = resp["choices"][0]["message"]["content"]
        parsed = _extract_json_object(raw_content)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if parsed is None:
            raise ValueError(f"MiniCPM 输出非合法 JSON: {raw_content[:120]}")
        return _normalize_result(parsed, user_text), elapsed_ms

    async def direct_with_api(
        self,
        user_text: str,
        current_state: dict[str, Any] | None,
        base_url: str,
        model: str,
        api_key: str,
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model or "deepseek-chat",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_message(user_text, current_state)},
            ],
            "temperature": 0.6,
            "max_tokens": 280,
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
        parsed = _extract_json_object(raw_content)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if parsed is None:
            raise ValueError("External API did not return valid JSON")
        return _normalize_result(parsed, user_text), elapsed_ms


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]).strip() or "写代码有点困，来点提神但别太吵的轻爵士"
    d = MusicDirector()
    print("Director status:", d.status)
    res, ms = d.direct_with_minicpm(query)
    print(f"MiniCPM5-2B ({ms:.0f}ms):")
    print(json.dumps(res, ensure_ascii=False, indent=2))
