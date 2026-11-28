# PixelForge

PixelForge is a local Rust engine for indexed pixel art. The first slice generates native 16×16 sprites, lets an MCP client choose and edit them, and exports indexed PNGs and a transparent sprite sheet with atlas JSON. Editing supports canvases from 1×1 to 256×256, including 16, 24, 32, and 64 pixels. Generation uses the pinned `m-p2` model from [mini-pixel-art](https://huggingface.co/AnticPan/mini-pixel-art) with ONNX Runtime. See the [model survey and CPU measurements](research/feasibility.md).

## Build and run

On x86-64 NixOS:

```sh
nix-shell
cargo build --release --locked
mkdir -p assets/slime
sh scripts/download-model.sh model-m-p2
target/release/pixelforge --root assets/slime generate --revision 0 \
  --model-dir model-m-p2 --seed 5 --palette '10171f,28551d,529832,a7db50,f2e6a7' \
  'green slime'
target/release/pixelforge --root assets/slime export --revision 1 slime
```

The export is `assets/slime/export-slime/`. `sprite.png` is frame zero; `sheet.png` contains the frames in row-major order with transparent padding in the last row; `atlas.json` gives image dimensions and one rectangle and duration per frame. Use `--columns N` for a sheet with more than one column. Export IDs are single-use.

Outside Nix use Rust 1.92 or later and supply an absolute path to `libonnxruntime.so` with `--ort-library` or `PIXELFORGE_ORT_LIBRARY`. The Rust binding is compiled against ONNX Runtime API 27; CPU was tested with 1.27.0. You can open an MCP project without a model to create and edit sprites without loading ONNX Runtime.

The pinned shells use a minimal ONNX Runtime build. Nix may need to build it from source on first use if the overridden package is absent from your binary cache.

For CUDA, enter `nix-shell --arg cuda true` and pass `--provider cuda` to `generate` or `mcp`. The CUDA shell requests the nixpkgs ONNX Runtime 1.27.1 build with CUDA 12.8 and cuDNN 9, targeting Ampere compute capability 8.6. It needs an active NVIDIA driver compatible with CUDA 12.8; `nvidia-smi` must work and the driver's userspace library must be visible (normally `/run/opengl-driver/lib` on NixOS). CUDA setup errors fail startup instead of silently opening a CPU-only session. ONNX Runtime may still place individual unsupported operations on CPU. The 1 GiB CUDA arena limit does not include every GPU allocation. GPU performance and driver compatibility require verification on the RTX 3050.

Only the explicit download script fetches model files. It pins the snapshot, verifies the inference files, and fetches the upstream license and notice. The application checks model and vocabulary digests on startup, disables ONNX Runtime telemetry, and never reads API credentials for inference. Python is used only for research and independent export tests.

## OpenCode and OpenChamber

Add this entry to the workspace's `opencode.json` using absolute paths. In OpenChamber, use a workspace connected to that OpenCode configuration.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "pixelforge": {
        "type": "local",
        "command": [
          "/absolute/path/to/target/release/pixelforge",
          "--root", "/absolute/path/to/assets/slime",
          "mcp",
          "--model-dir", "/absolute/path/to/model-m-p2",
          "--ort-library", "/absolute/path/to/libonnxruntime.so"
        ],
        "codemode": false
      }
    }
  }
}
```

Check the connection with `opencode mcp list` or `/mcps`. In the OpenCode 2.4.2 test, the workspace file was read but the server did not appear in the MCP list. If that happens, register the server on the running OpenCode instance using its [runtime MCP API](https://opencode.ai/docs/openapi.json): `PUT /api/experimental/mcp/pixelforge` with `{"config": <the pixelforge server object above>}`, then `POST /api/experimental/mcp/pixelforge/connect`. Both calls must use the same instance and workspace. This route reported PixelForge as `connected`; runtime registrations may need to be repeated after restarting OpenCode.

An agent can call `project_status`, then `generate_candidates` or `create_sprite`. The generation tool returns an image and generation ID; `select_candidate` saves a zero-based candidate left-to-right. `edit_sprite` applies one batch, `preview_sprite` returns an integer-zoom PNG, and `validate_sprite` checks the document before `export_sprite`. `edit_history` supports undo and redo within the server session. Write calls take the current `expected_revision`; refresh it after any committed change. Generate calls accept one to four candidates and a fixed palette of 1–255 opaque RGB triples. Pixel index 0 is transparent, including in exported PNGs. Prompts work best as short English noun phrases; unknown words and truncation are reported.

Each root holds one editable sprite in `project.json`, with layers and frames. Use a separate root per asset. One process owns a root at a time; use MCP inspection and exports while that server is running. Mutations validate before publishing an atomic snapshot; undo/redo history and unselected candidates are kept in memory. Generation is single-job, cancellable between ONNX steps, with a 30-second default deadline. CPU/GPU results need not be pixel-identical to each other or to upstream’s NumPy RNG.

## Verify

```sh
cargo test --locked --all-targets
PIXELFORGE_TEST_MODEL_DIR="$PWD/model-m-p2" \
  cargo test --locked cpu_reference_sampler_parity -- --ignored
python3 tests/mcp_smoke.py target/release/pixelforge \
  model-m-p2 "$PIXELFORGE_ORT_LIBRARY"
```

The MCP smoke test uses Pillow 13 to independently decode the asset bundle and compare exact pixels and frame metadata. The sampler parity test needs the same model files and runtime configuration as generation.
