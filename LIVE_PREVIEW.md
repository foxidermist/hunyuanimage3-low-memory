# HunyuanImage3 Live Preview

## Image Edit diffusion preview

`Hunyuan Instruct Image Edit` can display intermediate denoising results while
generation is running.

Controls:

- `diffusion_preview`: enables or disables intermediate previews
- `diffusion_preview_every`: number of diffusion steps between previews
- `diffusion_preview_max_size`: maximum preview dimension

The preview decodes the predicted clean latent rather than the current noisy
latent:

    x0_pred = x_t - sigma * velocity

Recommended settings for a 40-step generation:

- `diffusion_preview = true`
- `diffusion_preview_every = 4` or `5`
- `diffusion_preview_max_size = 512`

Each diffusion preview performs an additional VAE decode. With BF16 CPU and
SSD offload this increases runtime and memory traffic.

If preview decoding fails or runs out of CUDA memory, preview is disabled and
the main generation continues.

## Tiled refinement preview

`Hunyuan Instruct Tiled Refine` can display the current combined canvas after
completed tiles.

Controls:

- `tiled_preview`: enables or disables canvas previews
- `tiled_preview_every`: number of completed tiles between previews
- `tiled_preview_max_size`: maximum preview dimension

Recommended settings:

- `tiled_preview = true`
- `tiled_preview_every = 1`
- `tiled_preview_max_size = 1024`

Tiled preview reuses the already decoded tile results and is considerably
less expensive than diffusion preview.
