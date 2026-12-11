#!/usr/bin/env python3
"""Convert mrt3_base.safetensors (fp32, ~9.0 GB) to mrt3_base_bf16.safetensors (~4.6 GB).

Casts `params/depthformer/*` tensors to bfloat16 while keeping `params/soundstream/*`
(SpectroStream STFT/iSTFT) in float32 for pristine 48kHz stereo audio.
"""

import pathlib
import time
import jax.numpy as jnp
import safetensors.flax as st_flax

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "magenta-rt-v3" / "checkpoints" / "mrt3_base.safetensors"
DST = ROOT / "magenta-rt-v3" / "checkpoints" / "mrt3_base_bf16.safetensors"


def main() -> int:
    if not SRC.exists():
        print(f"[ERROR] Source checkpoint not found: {SRC}")
        return 1
    t0 = time.perf_counter()
    flat = st_flax.load_file(str(SRC))
    print(f"Loaded fp32 checkpoint in {time.perf_counter() - t0:.1f}s ({len(flat)} tensors)")

    out = {}
    cast_cnt = 0
    for k, v in flat.items():
        if k.startswith("params/depthformer/") and v.dtype == jnp.float32:
            out[k] = v.astype(jnp.bfloat16)
            cast_cnt += 1
        else:
            out[k] = v

    t1 = time.perf_counter()
    st_flax.save_file(out, str(DST))
    size_mb = DST.stat().st_size / (1024 * 1024)
    print(f"Saved {DST.name} ({cast_cnt} tensors cast to bf16) in {time.perf_counter() - t1:.1f}s -> {size_mb:.1f} MB")
    print("You may now delete mrt3_base.safetensors to free ~9 GB of disk space.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
