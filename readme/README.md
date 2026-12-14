# XenoTagger user manual

XenoTagger captions images for LoRA training datasets. Point it at a
folder, and every image gets a caption file next to it, named after the
image, that trainers like OneTrainer or kohya read.

Throughout this manual, an image called `wolf.png` is used as the
example: its caption file is `wolf.txt`, and the file with its pieces
`wolf.xtag.json`. Your images' files are named after them the same way.

The captions come from a **pipeline** you put together:

- **Hydra** (optional) - an e621 tagger that lists tags for the image.
- **llama-server** - runs a vision language model (a GGUF file, e.g.
  Gemma 4) through [llama.cpp](https://github.com/ggml-org/llama.cpp),
  on your computer or another one. Each **variant** - a named prompt -
  writes its own caption, so one image can get a long, a medium and a
  short caption, each on its own line.
- **Furrence2** (optional) - a small, fast captioner that writes from
  the image and Hydra's tags.

What each of them made is kept per image in `wolf.xtag.json`, so you
can add a variant later, fix one caption by hand or change how the
caption file is put together, without captioning everything again.

## Where to start

New to XenoTagger? Follow the **[First run walkthrough](firstrun.md)**:
install llama.cpp, pick a model, start the pipeline, caption a folder,
review it.

Not sure which vision model to use? See
**[Which model?](tab-models.md#which-model)**.

## The tabs

| Tab | What it's for |
|---|---|
| [Single image](tab-single-image.md) | Caption one image and see every piece before saving. |
| [Batch processing](tab-batch-processing.md) | Caption a whole folder. |
| [Review](tab-review.md) | Go through a folder's captions, fix or delete pieces, caption single images again. |
| [Tools](tab-tools.md) | Folder maintenance: import outside captions, rewrite caption files, remove pieces, fix unreadable files. |
| [Models](tab-models.md) | Download models and pick the vision model. Includes the model recommendations. |
| Settings | Everything else, in the sub-tabs below. |
| [Debuglog](tab-debuglog.md) | The app's log and llama-server's output, live. Hidden until turned on in Settings – Debug. |

Single image and Batch processing only work while the pipeline is
started. The status bar at the bottom of every tab shows the version,
whether the pipeline is started (`Pipeline: started`) and what's running.

### Settings

| Sub-tab | What it's for |
|---|---|
| [Pipeline](tab-settings-pipeline.md) | What runs (tagger, captioners, llama variants with their prompts), Start/Stop, how the caption file is put together, the caption files. |
| [Llama](tab-settings-llama.md) | Managed or external llama-server, installing llama.cpp, generation settings, image resizing. |
| [Hydra](tab-settings-hydra.md) | Installing Hydra, which tags it keeps. |
| [Furrence2](tab-settings-furrence2.md) | Installing Furrence2, caption length. |
| [API](api.md) | Remote control for scripts and other programs. |
| [Debug](tab-settings-debug.md) | Extended logging, the Debuglog tab. |

**Save settings** and **Restart app** at the bottom apply to all
sub-tabs. A started pipeline keeps the settings it was started with -
restart it to apply changes.

## Without the web interface

- [CLI](cli.md) - caption a folder from the command line (`cli.cmd`), and install everything without the web interface.
- [API](api.md) - control the running app from scripts or other programs.

## FAQ

- [Which model?](tab-models.md#which-model) - the recommended vision models, with pros and cons.
- [Hydra confidence & threshold](faq-hydra-setting.md) - what Hydra's Confidence and Threshold sliders do.
- [Hydra implications](faq-hydra-implications.md) - how the Implications mode handles tags that imply each other.
- [Linux](faq-linux-considerations.md) - what works on Linux.
- [Reinstalling the Python environment](faq-reinstall-python.md) - when the app won't start after moving or breaking its install.

---

[Next: First run walkthrough →](firstrun.md)
