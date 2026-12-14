# CLI (command line)

`cli.cmd` captions a folder without the web interface - the same batch
run as the [Batch processing](tab-batch-processing.md) tab, for scripts,
scheduled jobs or a remote machine. It uses the same settings as the
web interface (`webui\config\settings.json`): the pipeline, its
variants, the Output settings, the active model. Set things up in the
web interface once, then run the CLI.

Each run starts the pipeline, captions the folder and stops the pipeline
again. Don't run it while the web interface has its pipeline started -
both would load the models.

## Captioning a folder

```
cli.cmd --dir D:\dataset\images
```

| Option | What it does |
|---|---|
| `--dir <folder>` | The folder to caption. Required (except for the install options below). |
| `--existing missing` | Default. Only make what's missing - Batch's **Only add what's missing**. |
| `--existing redo` | Redo the pipeline's pieces, keep the others - Batch's **Redo this pipeline's pieces, keep the others**. |
| `--trigger-word <word>` | Becomes the trigger word of every image. `--trigger-word ""` works like Batch's empty field: `missing` keeps each image's own, `redo` removes it. Left out, the default from Settings – Pipeline is used. |
| `--model <name>` | Use another llama model for this run only, e.g. `unsloth-gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_XL` (folder/file name without `.gguf`). If the name is wrong, the CLI lists the valid ones. |
| `--mmproj <name>` | The matching mmproj, same form. Without it, the largest mmproj in the model's folder is used. |

What each `--existing` choice does to images that already have captions,
and where the tags come from with Hydra on or off, is explained on the
[Batch processing](tab-batch-processing.md) page. Images with their own
`wolf.txt` (no `wolf.xtag.json`) are always skipped and counted in the
summary.

The CLI prints one line per image (and the caption it wrote), then a
summary. It exits with `0` when everything was captioned, `1` when an
image failed or the run stopped, and `2` when the options or the
pipeline settings are wrong (it says what's wrong).

## Logging

| Option | What it does |
|---|---|
| `--log-file <file>` | Also writes the printed lines to this file. |
| `-v`, `--verbose` | Prints the details too: prompts, token and context use, timings, what a thinking model reasoned - the same as **Extended logging** in [Settings – Debug](tab-settings-debug.md). |
| `--debuglog <file>` | Writes those details to this file, while the screen stays at the normal lines. |

The CLI doesn't write `webui\logs\app.log` - that's the web interface's
log.

## Installing without the web interface

| Option | What it installs |
|---|---|
| `--install-llama [build]` | llama.cpp. `build` is `cuda-13` (default), `cuda-12`, `rocm` or `cpu` - the same choices as on [Settings – Llama](tab-settings-llama.md). |
| `--install-hydra` | Hydra's dependencies and its model (about 1GB). |
| `--install-furrence2` | Furrence2's dependencies and its model (3.3GB, converted to 1.6GB). |

Each installs and exits. Models for llama-server are downloaded in the
web interface's [Models](tab-models.md) tab, or put into `webui\models\`
by hand.

`cli.cmd --help` lists every option.

## Related

- [Batch processing tab](tab-batch-processing.md) - the same run in the web interface.
- [Settings – Pipeline](tab-settings-pipeline.md) - what the CLI runs.

---

[← Debuglog tab](tab-debuglog.md) · [Manual home](README.md)
