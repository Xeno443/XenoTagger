# XenoTagger

A vibe-coded Gradio + CLI tool for captioning images for LoRA dataset preparation.
Point it at a folder of images and it writes a `.txt` caption next to
each one, made by a pipeline you set up:

- a local (or remote) **llama.cpp** vision model, with as many named
  prompts as you like - e.g. a long, a medium and a short caption per
  image, one per line,
- optionally the **RedRocket Hydra** e621 tagger, whose tags help the
  vision model and can go into the caption file too,
- optionally **Furrence2**, a small captioner that writes from Hydra's
  tags.

Every piece is kept per image, so you can add a prompt later, fix one
caption by hand in the Review tab, or change how the caption file is put
together, without captioning everything again.

## Install

Tested on Windows; may work on Linux too. The setup scripts and the
in-app llama.cpp installer are Windows-specific, but the core app has no
platform-specific code - running against an external, self-managed
llama-server should work fine.

A prepackaged release zip with everything already set up is planned for
later. Until then, get the code one of these ways:

- Download [`setup-portable.bat`](https://github.com/Xeno443/XenoTagger/blob/main/setup-portable.bat) into an empty folder and run it. It installs a portable Python and Git, fetches the rest of the app from GitHub, and finishes setup automatically.
- Download the whole repo as  a Zip using GitHub's ["Download ZIP"](https://github.com/Xeno443/XenoTagger/archive/refs/heads/main.zip) button, extract it, then run a setup script (see below).

- If you already have Git installed on your system, do a standard `git clone`
  ```
  git clone https://github.com/Xeno443/XenoTagger.git
  cd XenoTagger
  ```

Then run one of the following setup scripts:

### Portable environment

```
setup-portable.bat
```

This downloads its own Python and Git into `system\`, without affecting
any system-wide installation. If the app code isn't there yet, it fetches that too before finishing.

### Using your own Python

Requires Python and git already installed and available on PATH.

```
setup-venv.bat
```

This creates a `.venv\` using the systemwide Python.

## Launch

```
run.cmd
```

(GUI) or `cli.cmd` (headless batch captioning, see the
[CLI page](readme/cli.md)). Both auto-detect whichever setup you used
above.

## First launch

XenoTagger needs a llama.cpp build and a vision-capable GGUF model to
caption images. Both are installed from within the app (Settings → Llama
and the Models tab) after the first launch; then Settings → Pipeline
starts everything.

For a full walkthrough of these steps, and a reference for every tab in
the interface, see the [user manual](readme/README.md) - start with its
[first run walkthrough](readme/firstrun.md).

## Models

The Models tab offers a curated selection of vision models for download,
including Gemma 4, Qwen (huihui-ai's abliterated versions) and
JoyCaption. Recommended for captioning: **Gemma 4 26B-A4B** (fast, also
on 8-16GB cards) and **Gemma 4 31B** (a bit more careful, slower) - see
[Which model?](readme/tab-models.md#which-model).

Any GGUF vision model can be used: place the model file and its matching
`mmproj` file in a folder under `webui/models/`, then refresh the Models
tab to detect it.

## System requirements

- Windows 10/11 (tested); Linux is untested but expected to work with an
  external llama-server
- An Nvidia or AMD GPU is recommended (CUDA and ROCm builds are
  available). CPU-only operation is supported but slow.
- 8GB VRAM is the practical floor - llama.cpp's partial offload handles
  the rest - with 12–16GB more comfortable. Additional VRAM allows larger
  vision models at higher quality.
- Sufficient disk space for models - vision GGUFs commonly run several GB
  each.
- The optional Hydra tagger (~1GB model) and Furrence2 (1.6GB model)
  install PyTorch on demand; neither is required for basic captioning.
