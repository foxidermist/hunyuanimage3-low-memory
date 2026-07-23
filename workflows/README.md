# Example Workflows

These are schema-safe ComfyUI workflows for the experimental full-BF16
CUDA/CPU/disk-offload path.

## Important

After importing a workflow:

1. Select the installed HunyuanImage-3.0-Instruct model in the loader.
2. For Image-to-Image, select an input image before Queue.
3. Keep `use_disk_offload=true`, `blocks_to_swap=0`, and choose a fast SSD.

The workflow JSON explicitly stores every widget input. It also includes
ComfyUI's hidden `control_after_generate` value immediately after the seed.
Older hand-written examples omitted that value, which shifted every later
widget and caused validation or execution errors.

## Saved low-memory settings

- `vram_reserve_gb`: 8
- `cpu_memory_limit_gb`: 32
- `blocks_to_swap`: 0
- `use_disk_offload`: true
- `moe_drop_tokens`: true
- `vae_dtype`: bfloat16
- `bot_task`: image
- `steps`: 40

The disk-offload directory is intentionally blank, so the node uses its
portable platform default. A custom SSD directory can be entered manually.
