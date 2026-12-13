# ComfyUI ACE Music V1 Flash GGUF

An experimental ComfyUI custom node that loads the **audio.cpp ACE Music V1 Flash F16 GGUF** as native ComfyUI `MODEL`, `CLIP`, and `VAE` outputs. Keep using ComfyUI's ACE Music plan/ABC, conditioning, sampler, and audio decoder nodes.

This is a compatibility loader for one specific all-in-one GGUF layout. It does not run the audio.cpp executable. **Q8, Q4, other GGUF files, and quantized inference are not supported.**

## Requirements

- A ComfyUI build with native ACE Music V1 Flash nodes. The smoke test used development commit [`35415aed11de69d5aee991790e29648e3dabfacd`](https://github.com/Comfy-Org/ComfyUI/commit/35415aed11de69d5aee991790e29648e3dabfacd) (runtime reported 0.48.0).
- [audio-cpp/ACE-Music-V1-Flash-GGUF](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF), **`ace-music-v1-flash-f16.gguf`**. The tested file is 10,301,629,120 bytes; SHA-256 `cc6ab39500275742269dd358fd52e9b02daf8dd08facd5465b8a8ee8ff0efb86`.
- The Python packages already required by ComfyUI, including PyTorch and safetensors. No audio.cpp installation is needed.

## Installation

### 1. Install the custom node

From the ComfyUI root directory, clone this repository into `custom_nodes`:

```bash
git clone https://github.com/joonsoome/ComfyUI-ACE-Music-V1-Flash-GGUF.git custom_nodes/ComfyUI-ACE-Music-V1-Flash-GGUF
```

Use an existing ComfyUI Python environment; this node has no separate installation command for audio.cpp or a BF16 checkpoint.

### 2. Download the F16 GGUF

Download [`ace-music-v1-flash-f16.gguf`](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/64e7b49ec800af688b0c7d7670d9274eb51fd8ec/ace-music-v1-flash-f16.gguf) and place it under an `audio_encoders` model directory using this **exact relative path**:

```text
ComfyUI/models/
└── audio_encoders/
    └── ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf
```

For example, on Linux, from the ComfyUI root directory:

```bash
mkdir -p models/audio_encoders/ACE-Music/audio-cpp
curl --fail --location --output models/audio_encoders/ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf.part \
  https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/64e7b49ec800af688b0c7d7670d9274eb51fd8ec/ace-music-v1-flash-f16.gguf && \
  mv models/audio_encoders/ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf.part models/audio_encoders/ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf
sha256sum models/audio_encoders/ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf
```

The SHA-256 for this tested revision is `cc6ab39500275742269dd358fd52e9b02daf8dd08facd5465b8a8ee8ff0efb86`. On other systems, download the linked file in a browser and place it at the same relative path.

### 3. Optional: use an external model directory

The loader resolves the file through ComfyUI's `audio_encoders` search paths. If your model store is outside the ComfyUI installation, register it in `extra_model_paths.yaml`. For example, an external store rooted at `/mnt/data/ComfyUI` can use:

```yaml
external_ssd:
  base_path: /mnt/data/ComfyUI
  audio_encoders: models/audio_encoders
```

With that example, the complete model path is `/mnt/data/ComfyUI/models/audio_encoders/ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf`. Add `audio_encoders` to an existing entry if one already points to your model store; do not duplicate its key. Change `base_path` to match your own system.

### 4. Restart ComfyUI

Restart ComfyUI after installing the node and model. The node appears as **ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Experimental)**. A separate BF16 checkpoint is not required.

## Use

An example workflow is available at [ACE Music Flash F16 GGUF](example_workflows/ACE_Music_Flash_F16_GGUF.json) and in ComfyUI's custom-node workflow templates.

1. Open a native ACE Music V1 Flash workflow, such as the [official text-to-music workflow](https://comfy.org/hub/workflows/ace-music-v1-flash-text-to-music/).
2. Replace its checkpoint loader with **ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Experimental)**.
3. Connect `MODEL`, `CLIP`, and `VAE` to the same inputs used by the original loader. Keep the native ACE Music nodes and sampler settings you prefer.
4. Set the caption and optional lyrics, then queue the workflow. Save audio with a native audio save node.

This generates new music; it does not enhance an existing audio file. The same seed does not guarantee the same song across different weights, runtimes, or sampling configurations.

### Optional audio.cpp-style sampler

Replace KSampler with **ACE Music Sampler (audio.cpp style)** and connect the MODEL, positive conditioning, empty ACE Music latent, and seed. Connect its LATENT output to the existing audio VAE decoder. The defaults are AB3, 15 steps and seed 42; guidance is fixed at 1. This sampler accepts one empty audio latent at a time, not an existing latent or a noise mask.

It follows audio.cpp's Threefry noise layout, uniform flow schedule, and 768-frame windows with overlapping latent reference and blending. It still uses ComfyUI's model, conditioning, AB3/Euler implementation and VAE; the audio.cpp streaming decoder and its audio crossfades are not reproduced. Differences in numerical operations, token generation and decoding mean output is not bit-identical to audio.cpp. Only a short end-to-end generation and model-free window stitching have been checked; full-length audio quality remains unverified.

For audio.cpp-style audio stitching, connect the sampler directly to **ACE Music VAE Decode (audio.cpp style)** and connect the ACE VAE from the loader. The sampler retains its overlapping latent windows; the decoder runs the native ComfyUI VAE on each window and crossfades the overlapping audio without the generic audio node's automatic loudness normalization. It requires the sampler's unmodified LATENT output and a single ACE Music VAE. It does not run audio.cpp's decoder or guarantee matching its numerical output, and it does not apply a fade-in.

## Implementation and precision

The node reads the self-contained F16 GGUF and maps its language model, loop state, text encoders, diffusion model, and waveform decoder to native ComfyUI layouts. Tokenizer files and logical tensor shapes are read from the GGUF. The included `ace_music_flash_schema.json` records expected native tensor shapes for compatibility validation and contains no weights. Audio.cpp's phase-packed decoder kernels are unpacked into transposed convolutions. Its fused decoder bias is represented as one bias plus a zero bias, so arithmetic order can differ from audio.cpp.

**F16 refers to the source package's weight storage**, not a guarantee that every operation runs in FP16. On the tested ComfyUI build, the diffusion model selected BF16, the CLIP wrapper and VAE selected FP16, and parts of text generation used BF16. This node does not change global precision settings. Output is not guaranteed to match audio.cpp bit for bit.

## Validation and limitations

On Linux/aarch64 with NVIDIA GB10, the tested F16 package passed tensor shape checks and all eight decoder-kernel unpack/repack checks. A two-second instrumental passed native ABC/plan → conditioning → KSampler → VAE → FLAC, and a second run passed with the loader cached. One user reported improved perceived audio quality.

Full-length behavior, numerical decoder equivalence, Windows, macOS, other GPU types, and Q8/Q4 have not been validated. This node uses ComfyUI's internal model-loading APIs; compatibility with other ComfyUI versions is not guaranteed.

## Attribution and model license

ACE Music is created by TimeDomain. The [model weights and audio.cpp conversions](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF) use the **ACE Music V1 Flash Community License**, which has its own attribution and usage terms. Model weights are not included here.

The phase-packed decoder mapping was developed with reference to [audio.cpp's ACE Music converter](https://github.com/0xShug0/audio.cpp/blob/main/tools/gguf/ace_music_convert.py), copyright ShugoAI LLC, Apache-2.0. This repository's code is distributed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).
