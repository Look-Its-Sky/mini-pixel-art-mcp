# PixelForge: local generation feasibility

Survey date: 2026-11-27. The goal is to pick a native pixel generator and a small Rust document model for the first vertical slice. Upstream claims below are distinguished from local measurements.

## Upstream survey

| Project | Native output and practical quality | Local runtime, maturity, and license | Decision |
| --- | --- | --- | --- |
| [pixel-art-mcp v0.2.0](https://github.com/davidkim9/pixel-art-mcp/tree/v0.2.0) | Agent draws actual palette indices. Its showcase includes a four-direction walk, seam-checked tiles, and effects. Quality depends on the drawing agent. | Node.js 20+, MIT. Published stdio MCP server, 90 tools, indexed PNG, atlas metadata, GIF, and editable Aseprite round trips. Deterministic editor; no image-model latency or VRAM to compare. | Baseline for grid editing, previews, seam checks, and output compatibility. Keep PixelForge's public tool list smaller. |
| [Lumen 2.0.2](https://docs.rs/lumen-mcp-server/2.0.2/lumen/) | Rust sprite editing, atlases, QA, and Aseprite parsing. Its [document source](https://docs.rs/crate/lumen-mcp-server/2.0.2/source/src/doc.rs) stores RGBA layers and supports fractional opacity, blend modes, and floating-point scale. | Apache-2.0, published crate. Includes broader generation, upload, agent, and engine integrations. No directly comparable native-model benchmark in the crate docs. | Reuse format libraries and study bounded I/O independently. The whole crate and its document representation are a poor fit for the indexed-color invariant. |
| [RD Flow 64](https://github.com/Retro-Diffusion/rd-flow-64/tree/5ba5abdb5f07f8fe0c5a292c25b36a18a984d85b) | Native 64×64, real transparency, optional locked palette. Showcase covers detailed sprites; long captions are recommended. | Released PyTorch package and ComfyUI integration. 542 MB drawing model plus 6.2 GB prompt reader. Upstream reported 19 s CPU prompt read plus 0.8 s to draw four on a GPU capped to 2 GB (~0.8 GB VRAM, 7 GB RAM); Xeon CPU-only ~19 s + 95 s. MIT code; model use noncommercial, outputs separately usable subject to the model license, including its training prohibition. | Useful 64×64 quality reference, too heavy and restrictive for the default. Any optional adapter must use explicit local files and bypass prompt expansion, which can use ambient API credentials. |
| [LiliPixel V1](https://huggingface.co/Pinkstack/LiliPixel-V1-190M/tree/cd635bfd18bd838d0137aa6450e1fbba269a9d9a) | Direct RGBA at 16/32; 64 is effectively opaque. Upstream recommends selecting from multiple seeds, especially for 64. | 191M drawing parameters plus ~346M separate Voyage text encoder. Card claims ~1 GB BF16, without a reproducible peak/latency measurement. Custom Diffusers pipeline, `trust_remote_code=True` quickstart and first-use downloads. Model declares OpenMDW-1.1; review encoder and data notices separately. | Consider for 32×32 or opaque 64×64 only after vetting and pinning local code and weights. |
| [Pixie](https://github.com/QuarkOS/pixie/tree/98c5828f3456974d743eeb570aef0af56f3b9035) | Separate 66M autoregressive models for indexed 16/32 sprites; palette/style conditions. Upstream reports rough samples and 32×32 magenta fringe; the web demo's candidate ranker is unreleased. | Apache-2.0 code/weights with Krea notice; external CLIP ViT-L/14 text encoder. Upstream reported ~6 minutes for 12 CPU sprites on an unspecified CPU and noted ~4.5 GB chat-worker memory; neither is an RTX 3050 measurement. Released Python sampler; no ONNX release in the documented path. | Useful 32×32 comparator once the first slice works, without depending on the web app. |
| [AnimGPT v3](https://huggingface.co/ihor-umanets/pixelsprite-animgpt-v3/tree/e5a4ad7c9d5a84efa6732cb8765f244b4584cfc7) | Reference-to-direction and reference-to-action at native 16/24/32, with sampling restricted to source colors. Upstream reports better same-direction motion than new-angle consistency; view errors propagate. | 39.2M, ~157 MB FP32 weights; runnable example and ONNX prefill + cached-step graphs with a parity report. 256–1,024 autoregressive steps per output frame; no matching wall-clock or memory measurement. CC BY-NC 4.0 weights and upstream Qwen research-license notice. | Explicit opt-in research comparator for walking/directions. Use deterministic motion for the default. |
| [mini-pixel-art](https://huggingface.co/AnticPan/mini-pixel-art/tree/bd954d7888f863e37a6af8846bb523bf6aec214f) | Native 16×16 transparent sprites, short English captions, closed vocabulary. Upstream reports near-duplicate colors and limited fine details. | Standalone PyTorch and ONNX samplers plus browser demo. `m-p1` is 4.35M parameters and `m-p2` is 4.36M. MIT code and weights with a Krea-derived training-data notice. | Best first candidate: fixed-size native output, dynamic batch, no encoder or VAE, and an existing reference sampler. |

## Measured CPU results

Host: Intel Core i5-6500T, four logical CPUs, 8 GiB RAM, Linux x86-64, no accessible NVIDIA driver or Nix installation. ONNX Runtime 1.27.0 CPU EP with its default session thread settings; NumPy BLAS capped at one thread. Each asset used a batch of four candidates, independent NumPy seeds 0–3, and the published 16-step sampler. Batch times include sampling and palette snapping, exclude session initialization and PNG I/O, and include the first (cold) batch. Peak RSS is for the full research process, including Python and PNG output; this is a single run per model.

| Model | ONNX file | Session load | Median batch of four (range) | Peak RSS | Mean distinct opaque colors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m-p1` | 16.85 MiB | 0.120 s | 4.00 s (3.56–4.68 s) | 174.8 MiB | 51.0 |
| `m-p2` | 16.73 MiB | 0.137 s | 1.69 s (0.79–2.36 s) | 139.2 MiB | 68.5 |

Both yielded exactly 16×16 pixels, binary alpha, and opaque colors from the upstream palette for all 56 outputs. Repeating the grass batch with the same noise reproduced identical RGBA on each model. All prompt words were in vocabulary. A separate Rust smoke program using `ort` 2.0.0-rc.14, `load-dynamic`, `api-27`, and the same CPU shared library loaded both graphs and returned 8,192 finite values each (`[8,4,16,16]`, including guidance inputs). That verified the Rust tensor/runtime boundary, not end-to-end Rust sampler parity or CUDA.

Visual review of the unretouched contact sheets: knight, slime, chest, potion, and sword read clearly on both models. Two of four `m-p1` wizard samples rendered a staff without a character; all four `m-p2` samples showed both. Neither model drew a usable seamless grass tile: all eight candidates looked more like grass props on transparent backgrounds. `m-p2` trades cleaner color clusters for speed and had a better wizard result on this small set. Choose **`m-p2`** for the first slice, with quantization to a caller-supplied palette at the generation boundary and candidate selection rather than a bespoke ranker. Keep `m-p1` as an evaluation reference. This is a small internal visual review, not a general model-quality ranking.

For an interoperability baseline, Pillow decoded actual `pixel-art-mcp` v0.2.0 showcase outputs: an opaque indexed grass strip (three 16×16 tiles), an indexed hero sheet with binary transparency (twelve 32×32 frames), and an indexed explosion sheet with binary transparency (seven 32×32 frames). All three had companion JSON with rectangles, durations, and pivots. Pillow also opened the upstream walk and explosion GIFs as looping previews. These are independent reads of upstream assets; PixelForge format round trips and runtime agent comparisons have yet to be performed.

## Proposed first vertical slice

- **Document:** One Rust package with a private indexed document type, a separate model adapter, and a thin CLI/MCP layer over the same service. Use one immutable RGB palette per sprite (at most 255 opaque entries) with index 0 as the only transparent entry. Use checked integer dimensions, coordinates and total cel bytes; every cel covers the same canvas. Compose visible layers bottom-to-top with index 0 as a no-op. Support 16/24/32/64 and other bounded sizes for editing; generation initially supports 16×16 only and rejects incompatible sizes.
- **Editing and persistence:** Atomic edit batches for pixel runs/grid stamps, rectangle fills, frame duplication, layer visibility and integer translate/flip; include a bounded undo/redo history. Persist a versioned project snapshot after validation. Use a project write lock plus expected revisions for concurrent writers, stage temp files in the destination directory, sync, rename, and sync the parent. Publish sheet PNG and metadata together via a new validated export directory. Keep message, project, preview, and history sizes bounded before allocation.
- **Generation:** `m-p2` via Rust `ort` and the existing opset-17 graph. The graph is one denoiser step; adapt the small upstream tokenizer and Euler/guidance loop and parity-test them against the reference using identical injected noise. Convert alpha and map opaque RGB directly to the locked palette with a documented deterministic tie-break. Reuse one session, cap batch at four initially, and expose CPU and explicitly requested CUDA providers. Return an explicit error if requested CUDA fails to register and report the active provider. Record prompt, per-candidate seed, RNG and sampler revision, model digest, provider, palette, and inference parameters. Set deadlines and cancellation at inference boundaries, and discard incomplete results. Download weights only through a separate explicit setup command with pinned filenames and hashes; inference never reads tokens or fetches weights.
- **MCP and exports:** Use the Rust MCP SDK over stdio with high-level typed operations for generation, candidate selection, batched editing, preview, validation and export. Use logical IDs under an operator-configured directory, with containment enforced on actual file opens; do not accept arbitrary paths from tools. Return a compact nearest-neighbor PNG contact sheet as MCP image content and short structured errors. Use the `png` crate to export indexed PNG (PLTE plus tRNS) and an indexed transparent sheet with integer frame rectangles and durations in JSON. Test against an independent image importer and the intended OpenCode/OpenChamber client. Match [OpenCode V2's local MCP configuration](https://opencode.ai/docs/mcp-servers#local).
- **Nix and CUDA:** Pin Nix inputs and Cargo dependencies. Supply a CPU development shell and a CUDA shell with a deliberately chosen ONNX Runtime/CUDA pair. [ort runtime loading](https://ort.pyke.io/setup/linking) can use a local absolute shared-library path with build-time downloads disabled; the probe succeeded with the binding compiled against API 27. For ONNX Runtime 1.27 GPU builds, the [official CUDA matrix](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) specifies CUDA 13.0 or a separate CUDA 12.8 build, both with cuDNN 9. The NixOS NVIDIA userspace driver must match the host driver; the CUDA provider libraries must resolve from the shell. Verify CPU and CUDA with the pinned Nix shells on the target laptop before reporting support.

The slice is ready to evaluate when one client can generate four candidates offline, preview and select one, edit it, reopen the persisted project, validate it, then export PNG and a multi-frame sheet that a separate importer reads with the expected indices, alpha, frame bounds, and durations. Test invalid and failed batches for rollback, parser limits, and deterministic composition with unit, property, and golden-image tests; exercise cancellation and stale revisions through integration tests.

After that gate, use layer cels and integer offsets to author a walk cycle, mirror eligible facings, and attach weapons to anchors. Model sword swings as hand/weapon keyframes plus a deterministic trail, and fire spells as seeded particles plus palette cycling. Validate stable pivots and frame geometry, palette consistency and the wraparound motion step. Compare the walk against AnimGPT on the same input in a separately licensed experiment. Compare grass against deterministic seam-checked tile construction. Human scoring should cover silhouette readability, brief adherence and animation consistency at 1× and zoom; capture cold/warm latency, peak CPU RSS/VRAM, and completed versus attempted end-to-end agent tasks on the laptop. Aseprite/GIF export, parser fuzzing and the full animated-asset comparison belong after the first slice.

## Reproduce the CPU probe

Python is used only here to run the existing reference sampler. The only network steps are installing the research tools and explicitly downloading the pinned model files. The generated PNGs are raw RGBA evaluation outputs, not PixelForge's indexed export.

```sh
python3 -m venv /tmp/opencode/pixelforge-probe/venv
root=/tmp/opencode/pixelforge-probe
"$root/venv/bin/pip" install onnxruntime==1.27.0 numpy==2.5.5 pillow==13.0.0
revision=bd954d7888f863e37a6af8846bb523bf6aec214f
mkdir -p "$root/snapshot/m-p1" "$root/snapshot/m-p2"
for file in mini_pixel_art_onnx.py vocab.json palette.bin \
            m-p1/config.json m-p1/model.onnx m-p2/config.json m-p2/model.onnx; do
  curl -qfsSL "https://huggingface.co/AnticPan/mini-pixel-art/resolve/$revision/$file" \
    -o "$root/snapshot/$file" || exit 1
done
for model in m-p1 m-p2; do
  env -i PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 "$root/venv/bin/python" \
    research/probe_mini_pixel_art.py "$root/snapshot" "$model" "$root/$model"
done
```

The probe writes native sprites, nearest-neighbor contact sheets and per-prompt metrics. SHA-256 of the measured ONNX files:

```text
9463bbafc304d173488a736bfc1dac7c407883d8b792a5968fdb40637428e747  m-p1/model.onnx
c8809d3592081c46acf88409b44e1f08d3c7bb1412a73c159206604b25964040  m-p2/model.onnx
```
