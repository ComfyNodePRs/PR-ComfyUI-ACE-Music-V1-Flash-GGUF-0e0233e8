# ComfyUI ACE Music V1 Flash GGUF

An experimental ComfyUI custom node that loads the **audio.cpp ACE Music V1 Flash F16 GGUF** as native ComfyUI `MODEL`, `CLIP`, and `VAE` outputs. Keep using ComfyUI's ACE Music plan/ABC, conditioning, sampler, and audio decoder nodes.

This is a compatibility loader for one specific all-in-one GGUF layout. It does not run the audio.cpp executable. **Q8, Q4, other GGUF files, and quantized inference are not supported.**

## Requirements

- A ComfyUI build with native ACE Music V1 Flash nodes. The smoke test used development commit [`35415aed11de69d5aee991790e29648e3dabfacd`](https://github.com/Comfy-Org/ComfyUI/commit/35415aed11de69d5aee991790e29648e3dabfacd) (runtime reported 0.48.0).
- [audio-cpp/ACE-Music-V1-Flash-GGUF](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF), **`ace-music-v1-flash-f16.gguf`**. The tested file is 10,301,629,120 bytes; SHA-256 `cc6ab39500275742269dd358fd52e9b02daf8dd08facd5465b8a8ee8ff0efb86`.
- [Hippotes/ACE-Music-V1-Flash-ComfyUI](https://huggingface.co/Hippotes/ACE-Music-V1-Flash-ComfyUI), **`ace_music_v1_flash_bf16.safetensors`**. The current loader reads tokenizer data and expected tensor shapes from this checkpoint; it does not use its model weights. This dependency is required even though the GGUF contains tokenizer assets.
- The Python packages already required by ComfyUI, including PyTorch and safetensors. No audio.cpp installation is needed.

## Install

Clone this repository into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/joonsoome/ComfyUI-ACE-Music-V1-Flash-GGUF.git
```

Place the models in ComfyUI's normal model folders, using these **exact names and subdirectories**:

```text
ComfyUI/models/
├── audio_encoders/
│   └── ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf
└── checkpoints/
    └── ACE-Music/ace_music_v1_flash_bf16.safetensors
```

An equivalent `extra_model_paths.yaml` configuration works if it registers `audio_encoders` and `checkpoints`. Restart ComfyUI after installation. The node appears as **ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Experimental)**.

## Use

1. Open a native ACE Music V1 Flash workflow, such as the [official text-to-music workflow](https://comfy.org/hub/workflows/ace-music-v1-flash-text-to-music/).
2. Replace its checkpoint loader with **ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Experimental)**.
3. Connect `MODEL`, `CLIP`, and `VAE` to the same inputs used by the original loader. Keep the native ACE Music nodes and sampler settings you prefer.
4. Set the caption and optional lyrics, then queue the workflow. Save audio with a native audio save node.

This generates new music; it does not enhance an existing audio file. The same seed does not guarantee the same song across different weights, runtimes, or sampling configurations.

## Implementation and precision

The node reads the self-contained F16 GGUF and maps its language model, loop state, text encoders, diffusion model, and waveform decoder to native ComfyUI layouts. Audio.cpp's phase-packed decoder kernels are unpacked into transposed convolutions. Its fused decoder bias is represented as one bias plus a zero bias, so arithmetic order can differ from audio.cpp.

**F16 refers to the source package's weight storage**, not a guarantee that every operation runs in FP16. On the tested ComfyUI build, the diffusion model selected BF16, the CLIP wrapper and VAE selected FP16, and parts of text generation used BF16. This node does not change global precision settings. Output is not guaranteed to match audio.cpp bit for bit.

## Validation and limitations

On Linux/aarch64 with NVIDIA GB10, the tested F16 package passed tensor shape checks and all eight decoder-kernel unpack/repack checks. A two-second instrumental passed native ABC/plan → conditioning → KSampler → VAE → FLAC, and a second run passed with the loader cached. One user reported improved perceived audio quality.

Full-length behavior, numerical decoder equivalence, Windows, macOS, other GPU types, and Q8/Q4 have not been validated. This node uses ComfyUI's internal model-loading APIs; compatibility with other ComfyUI versions is not guaranteed.

## Attribution and model license

ACE Music is created by TimeDomain. The [model weights and audio.cpp conversions](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF) use the **ACE Music V1 Flash Community License**, which has its own attribution and usage terms. Model weights are not included here.

The phase-packed decoder mapping was developed with reference to [audio.cpp's ACE Music converter](https://github.com/0xShug0/audio.cpp/blob/main/tools/gguf/ace_music_convert.py), copyright ShugoAI LLC, Apache-2.0. This repository's code is distributed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).
