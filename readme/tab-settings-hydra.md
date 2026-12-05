# Settings – Hydra

Hydra 3.5 (RedRocket) is an e621 tagger: it looks at an image and lists
e621 tags for it, each with how sure it is. In the pipeline it's the
tagger - its tags become their own piece (`hydra`), go into the caption
file (depending on Settings – Pipeline's Output), and are handed to the
captioners: to every llama variant whose prompt contains `{tags}`, and
always to Furrence2.

Whether Hydra runs is its **Run** checkbox in
[Settings – Pipeline](tab-settings-pipeline.md); starting the pipeline
loads it. This page sets it up and decides which tags it keeps.

<!-- shot: settings-hydra.png - Settings → Hydra on a set-up install: status line, Model line + Show in Models, Install button greyed, Device, sliders, implications, filters, vocab -->
![Settings – Hydra](images/settings-hydra.png)

## Setup

- The status line says whether Hydra's dependencies are installed and
  whether it's loaded (and on which device). Below it, **Model:** says
  whether its model is downloaded; **Show in Models** opens the
  [Models](tab-models.md) tab on Hydra's row, where you download it
  (about 1GB).
- **Install Hydra dependencies** - installs PyTorch and the other Python
  packages Hydra needs. They aren't part of the base install and
  download several GB. Greyed out once they're installed.

## Device and tagging

All of these apply from the next pipeline start.

- **Device** - `CUDA` (default) or `CPU`. On CUDA, the pipeline loads
  Hydra before llama-server, so llama-server sizes itself around it. If CUDA isn't available, it falls
  back to the CPU.
- **Confidence** - default `0.5`, range `0.1` to `1.5`. How strict
  Hydra is per tag: lower gives more tags (and more wrong ones), higher
  gives fewer, surer tags.
- **Threshold** - default `0.1`, range `0.0` to `0.5`. A floor that
  works separately from Confidence: a tag whose track record on Hydra's
  own test data is worse than this is never kept. The
  [confidence & threshold FAQ](faq-hydra-setting.md) explains how the
  two work together.
- **Implications mode** - default `remove`. What happens with tags that
  imply each other (`canine` → `dog` → `dobermann`): with `remove`, only
  the most specific one is kept. The other modes are explained in the
  [implications FAQ](faq-hydra-implications.md).
- **Exclude categories (space-separated)** - default
  `artist copyright meta rating lore`. Whole e621 categories that are
  dropped; the defaults aren't useful in LoRA captions.
- **Exclude tags (space-separated)** - single tags that are always
  dropped. Empty by default.
- **Max tags (0 = no cap)** - default `0`. Keeps only the most certain
  tags up to this number.

## Tag vocabulary

- **Tag vocabulary CSV (Review tag autocomplete, restart to apply)** -
  default `webui\tags\e621.csv`. The list of e621 tags the tags boxes on
  the Single image and Review tabs suggest as you type. It's the whole
  e621 tag list, not just the tags Hydra knows, so you can add any tag
  by hand. **Browse...** picks another file. Applies after restarting
  the app.

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - turning Hydra on, Output settings for the tags.
- [Hydra confidence & threshold FAQ](faq-hydra-setting.md)
- [Hydra implications FAQ](faq-hydra-implications.md)
- [Models tab](tab-models.md) - downloading Hydra's model.

---

[← Settings – Llama](tab-settings-llama.md) · [Manual home](README.md) · [Settings – Furrence2 →](tab-settings-furrence2.md)
