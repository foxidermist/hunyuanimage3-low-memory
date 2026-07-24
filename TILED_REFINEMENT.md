# HunyuanImage3 Instruct Tiled Refinement by Multiplier

This release removes the failed experimental 2048x2048 resolution mode and
keeps the original HunyuanImage-3.0-Instruct resolution list unchanged.

## Tiled node interface

The tiled node now exposes one aspect-preserving scale control:

- ×1.5
- ×2
- ×3
- ×4
- ×5
- ×6
- ×7
- ×8

The final dimensions are derived from the incoming image:

- 1024x1024 ×4 -> 4096x4096
- 2048x512 ×4 -> 8192x2048
- 512x2048 ×3 -> 1536x6144

The automatic grid uses `ceil(multiplier)` positions on each axis:

- ×1.5 -> 2x2
- ×2 -> 2x2
- ×4 -> 4x4
- ×8 -> 8x8

Each cell receives proportional overlap/context, is resized to the incoming
image's nearest original Hunyuan bucket, refined, resized back, and blended
with cosine feathering.

## Defaults

- scale_multiplier: ×4
- tile_steps: 4
- max_tiles: 0
- refine_strength: 0.25
- feather: 128

## Image Edit resolution

`Hunyuan Instruct Image Edit` defaults to:

`Auto (model predicts)`

Only the original supported approximately 1MP resolution list is present.
There is no experimental 2048x2048 option.

If an old node still displays the removed option, stop ComfyUI, replace the
Python file, restart ComfyUI, perform a browser hard refresh, and recreate the
old Image Edit node. ComfyUI may preserve an obsolete combo value inside an
already-saved workflow.

## Model setup

Model:
https://huggingface.co/tencent/HunyuanImage-3.0-Instruct

Automatic scan location:

`<ComfyUI>/models/HunyuanImage-3.0-Instruct`

External example:

`D:/Models/HunyuanImage-3.0-Instruct`

Register the parent directory in `extra_model_paths.yaml`, restart ComfyUI,
then select the model in `Hunyuan Instruct Loader`.

## SSD offload

Recommended low-memory settings for a 12 GB GPU:

- use_disk_offload: true
- blocks_to_swap: 0
- cpu_memory_limit_gb: 32
- vram_reserve_gb: 8

GPUs below 24 GB are automatically clamped to a 5 GB reserve.

`disk_offload_dir` may be left blank. The node then uses its portable system
default. An absolute writable SSD folder may also be entered, for example:

`D:/HunyuanOffload`

With safetensors, that directory can remain empty because disk-mapped modules
may reference the original checkpoint shards directly.

## Runtime warning

Runtime grows approximately with the square of the multiplier. ×4 means
16 tile edits, while ×8 means 64. With full BF16 SSD offload, a complete run
can take many hours. Use `max_tiles=1` and `tile_steps=1` for a smoke test.
