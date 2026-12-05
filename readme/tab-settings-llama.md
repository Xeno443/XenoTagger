# Settings – Llama

How XenoTagger uses llama-server, the program that runs the vision
models (GGUF files, see the [Models](tab-models.md) tab): whether
XenoTagger starts it itself or connects to one you run, how it's
started, the generation settings and how images are resized before
they're sent. The prompts aren't here - they're the llama variants in
[Settings – Pipeline](tab-settings-pipeline.md).

Whether llama-server runs is its **Run** checkbox in Settings –
Pipeline; starting the pipeline starts it. Changes on this page apply
from the next pipeline start.

<!-- shot: settings-llama.png - Settings → Llama, Managed mode, llama.cpp installed: intro, Installed line, Model line + Show in Models, backend dropdown + Reinstall, port/GPU layers/context, generation group with thinking checkbox, resize group -->
![Settings – Llama](images/settings-llama.png)

Below the intro, **Installed:** says which llama.cpp build is installed,
and **Model:** which model is set as active; **Show in Models** opens
the Models tab on it.

## Server mode

- **Managed** (default) - the pipeline starts its own llama-server on
  this computer and stops it again. Needs llama.cpp installed (below)
  and a model set as active on the [Models](tab-models.md) tab. If a
  llama-server is already answering on the port, XenoTagger uses it and
  never stops it.
- **External** - XenoTagger only connects to a llama-server you run
  yourself, on this computer or another one. It never starts or stops
  that server, and that server decides which model it runs.

The page shows only the fields for the selected mode.

## Installing llama.cpp (Managed mode)

- The dropdown picks which build to install:
  - **CUDA 13 (newest, most Nvidia GPUs)** - the default.
  - **CUDA 12 (older Nvidia GPUs/drivers)**
  - **ROCm (AMD GPUs)**
  - **CPU only (no GPU)**

  Each installs the newest llama.cpp release that has that build.
- **Install llama.cpp** - downloads and installs it into the `llama`
  folder. Reads **Reinstall llama.cpp** once something is installed;
  installing another build replaces the old one. Not possible while
  llama-server runs - stop the pipeline first. Reinstall now and then to
  get support for newer models.
- **Abort install** - stops an install in progress.

## Managed server

- **Port (managed mode)** - default `8901`. The port llama-server runs
  on, on `127.0.0.1`.
- **GPU layers ('auto', 'all', or an exact number)** - default `auto`:
  llama-server puts as much of the model on the GPU as fits into the
  VRAM that's free when it starts, the rest runs on the CPU (slower,
  but it works). `all` forces everything onto the GPU. Leave it on
  `auto` unless you know you need something else.
- **Context size** - default `6144`. How many tokens one request can
  hold: the prompt, the image (about 500-600 tokens at 1 megapixel) and
  the answer together. Raise it together with Max tokens.
- **Extra llama-server arguments** - passed to llama-server as they
  are. Empty by default.

## External server (External mode)

- **External server URL** - default `http://127.0.0.1:8080`. Where your
  llama-server answers.
- **Verify** - checks that a llama-server answers there and which model
  it has loaded. Changes nothing.

## Generation

These apply in both modes, to every llama caption.

- **Temperature** - default `0.3`, range `0.0` to `2.0`. How much
  randomness goes into the wording. Low keeps captions factual. `0.0`
  isn't the default on purpose: with no randomness at all, a model that
  starts down a bad path (a loop, a refusal) has no way out.
- **Top-p** - default `0.9`, range `0.0` to `1.0`. Works together with
  Temperature; leave it.
- **Max tokens** - default `2048`. The most tokens one caption may use.
  A caption that hits it is cut off, and a cut-off caption isn't kept:
  the error quotes how it ended, so you can tell a model that repeats
  itself from a caption that's simply too long. A long caption of 200
  words is about 250 tokens, so 2048 leaves plenty of room.
- **Repetition penalty** - off by default, value `1.1` (range `1.0` to
  `2.0`). Makes the model less likely to repeat words it used in the
  last few dozen tokens. Turn it on if captions get cut off because the
  model repeats the same phrase over and over - the error shows whether
  it did. Higher values stop that more firmly but can make the wording
  odd, since normally repeated words get penalized too.
- **Let the model think before answering (needs higher Max tokens and
  Context size)** - off by default. Some models (Gemma 4, for example)
  can reason privately before they write the caption. That reasoning
  counts against Max tokens: in testing it took about 80% of every
  caption's tokens and time, mostly counting words and redrafting, and
  Gemma 4 26B-A4B often ran out before writing any caption at all. Off
  tells the model to answer right away. Models without a thinking mode
  aren't affected either way. If you turn it on, raise Max tokens (4096
  or more) and Context size to match.
- **Request timeout (seconds)** - default `300`. How long one caption
  may take before XenoTagger gives up on it. Raise it on slow hardware
  (a model mostly on the CPU) or with thinking on.

## Image resizing

Large images are made smaller before they're sent to the model - only
the copy that's sent; the file on disk is never changed. A vision model
turns an image into more tokens the bigger it is, so a large photo can
fill most of the context on its own and leave little room for the
caption. Hydra and Furrence2 prepare images their own way and aren't
affected.

- **Downscale oversized images before sending them to the model** - on
  by default.
- **Target resolution (megapixels)** - default `1.0`, range `0.1` to
  `4.0`. Larger images are scaled down to about this size; smaller ones
  are sent as they are (never scaled up).
- **Scale to multiple of** - on by default, value `64`. When an image is
  scaled down, both sides end up as a multiple of this number: the
  shorter side by scaling, the longer side by cutting a little off both
  ends instead of squashing it. That's the shape SDXL-type trainers
  expect, so the model sees the image the way the trainer will.

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - the prompts (llama variants), starting and stopping.
- [Models tab](tab-models.md) - which model llama-server runs, and which models to choose.
- [First run walkthrough](firstrun.md) - the setup in order.

---

[← Settings – Pipeline](tab-settings-pipeline.md) · [Manual home](README.md) · [Settings – Hydra →](tab-settings-hydra.md)
