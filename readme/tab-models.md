# Models tab

Every backend's models in one list: the vision models for llama-server,
Hydra's tagger model and Furrence2's model. Download them here, and pick
which vision model llama-server uses. Not sure which one to take? See
[Which model?](#which-model) below.

The tab always works, also while the pipeline is stopped or llama-server
runs in External mode.

<!-- shot: models-overview.png - Models tab, Show: All, a few curated + one local row, one Gemma row selected with Quant/mmproj dropdowns filled -->
![Models tab overview](images/models-overview.png)

## The list

- **Show** - all backends, or only one of them.
- **A** - a ★ marks the model each backend uses right now.
- **Backend** - whose model it is: llama-server, Hydra or Furrence2.
- **Model** - one row per model. For llama-server, a row is one folder
  under `webui\models\`, with all the sizes (quants) of that model.
- **Source** - `Curated` for a model from XenoTagger's built-in list
  (downloadable from here), `Manual` for one you put there yourself.
- **Local** - how many of the row's files are on disk, e.g. `2/5`.

Click a row to see it - that alone changes nothing.

## Choosing and downloading

<!-- shot: models-actions.png - dropdowns Quant + mmproj with "(on disk ...)"/"(download ...)" entries, action button reading "Download", Open settings, Refresh -->
![Quant and mmproj dropdowns with the action buttons](images/models-actions.png)

For a llama-server row, two dropdowns appear:

- **Quant** - which size of the model. Smaller quants need less memory
  and are a little less accurate.
- **mmproj** - the model's vision part. Any of them works; leave the one
  that's preselected.

In both, "(on disk, ...)" is downloaded already, "(download, ...)" isn't
yet, and ★ is the one in use.

- **Download** / **Set as active model** - one button. It reads
  **Download** while something you picked isn't on disk: the files are
  queued and download in the background. Once everything is there, it
  reads **Set as active model**: llama-server uses this model from the
  next pipeline start. If the pipeline is running, you're told to
  restart it (Settings – Pipeline). In External mode, or while a
  llama-server XenoTagger didn't start runs on its port, that server
  decides its model, so this is refused. Hydra and Furrence2 have just
  one model each - for them the button only downloads.
- **Open settings** - the selected backend's page in Settings.
- **Refresh** - looks for new or removed files in `webui\models\`.

While something downloads, a progress bar shows below the list with
**Abort all downloads**, which stops the current download and empties
the queue. One file downloads at a time.

## Your own models

Any GGUF vision model works with llama-server: put the model file and
its matching `mmproj` file into a new folder under `webui\models\` and
click **Refresh**. Files with `mmproj` in the name count as the vision
part, everything else as a quant. Files with `draft`, `dflash` or
`speculative` in the name are ignored (helper models for faster
generation, not caption models).

## Which model?

Two models are recommended for captioning, both from the curated list:
**Gemma 4 26B-A4B** and **Gemma 4 31B** (unsloth's versions). Both
describe explicit images without refusing, follow length instructions
well and name species and known characters from Hydra's tags. In a
side-by-side test with the same prompts, their captions were close to
equal.

| | Gemma 4 26B-A4B (MoE) | Gemma 4 31B (dense) |
|---|---|---|
| Speed | Very fast. Only about 4B of its 26B parameters work on each word, so it writes about 3-4 times faster than the 31B (about 195 vs 56 tokens per second on an RTX 5090). | Slower - every word goes through the whole model. |
| Smaller graphics cards | Stays fairly fast when it doesn't fit into VRAM and part of it runs on the CPU. | Slows down a lot when it doesn't fit (around 8-10 tokens per second on a 16GB card). |
| Captions | Sometimes adds a detail it can't really see, and hedges when Hydra's tags disagree ("seiza or wariza"). | A bit more careful with facts; picks one when tags disagree. |
| Sizes | 10.5GB (Q2_K_XL) to 23.3GB (Q6_K_XL) | 15.4GB (Q3_K_XL) to 27.5GB (Q6_K_XL) |

Rough guide for the quant, by graphics card - llama-server puts what
doesn't fit on the CPU, which works but is slower:

| VRAM | Suggestion |
|---|---|
| 8GB | 26B-A4B, Q2_K_XL or Q3_K_XL |
| 12GB | 26B-A4B, Q3_K_XL or Q4_K_XL |
| 16GB | 26B-A4B Q4_K_XL, or 31B Q3_K_XL if you don't mind waiting |
| 24GB and more | Either one, Q5_K_XL or Q6_K_XL |

Keep **Let the model think before answering** off on the
[Llama page](tab-settings-llama.md) (it's off by default) - with it on,
both Gemma models spend most of their time counting words before they
write anything.

The curated list has more:

- **Gemma 4 12B** - the smaller sibling of the two above.
- **Huihui Qwen3.6 27B** (dense) and **Huihui Qwen3.6 35B-A3B** (MoE),
  **Huihui Qwen3.8 27B**, **Huihui Qwen3-VL 8B** - Qwen vision models
  with refusals removed by huihui-ai ("abliterated"). Plain Qwen models
  refuse explicit images.
- **Qwen4 35B-A3B Uncensored** (MoE) - another uncensored Qwen; whether
  it refuses explicit images hasn't been tested.
- **JoyCaption Beta One 8B** - a model made only for captioning images.

## Related

- [Settings – Llama](tab-settings-llama.md) - llama-server, generation settings, the thinking switch.
- [Settings – Pipeline](tab-settings-pipeline.md) - starting the pipeline with the active model.
- [Settings – Hydra](tab-settings-hydra.md) / [Settings – Furrence2](tab-settings-furrence2.md) - installing their dependencies.

---

[← Review tab](tab-review.md) · [Manual home](README.md) · [Settings – Pipeline →](tab-settings-pipeline.md)
