# Settings – Furrence2

Furrence2 (lodestone-horizon/furrence2-large) is a small captioner made
for furry images. Unlike llama-server's models, it doesn't read a prompt:
it writes its caption from the image plus Hydra's tags, so it can only
run with Hydra in the pipeline. It takes about a second per caption and
writes its caption as its own piece (`furrence2`).

Whether Furrence2 runs is its **Run** checkbox in
[Settings – Pipeline](tab-settings-pipeline.md); starting the pipeline
starts it. Its model weights are licensed for non-commercial use only
(cc-by-nc-4.0).

<!-- shot: settings-furrence2.png - Settings → Furrence2 on a set-up install: intro, status, Model line + Show in Models, Reinstall button, the two length fields -->
![Settings – Furrence2](images/settings-furrence2.png)

## Setup

- The status line says whether its dependencies are installed and
  whether it's running. Below it, **Model:** says whether its model is
  downloaded; **Show in Models** opens the [Models](tab-models.md) tab
  on its row. The download is 3.3GB and is converted to a 1.6GB file
  right after.
- **Install dependencies** - installs what Furrence2 needs. It runs in
  its own background process with its own copy of an older
  `transformers` library (in the `furrence2\lib` folder), because its
  model code needs that version. Reads **Reinstall dependencies** once
  installed.

## Caption length

Furrence2 is told roughly how many words to write: 60 plus 2 for every
tag it gets, kept between these two values. All of it applies from the
next pipeline start.

- **Caption length, minimum** - default `150`. Images Hydra finds few
  tags for (often clothed, everyday scenes) still get a full
  description - Furrence2 adds what it sees in the image itself.
- **Caption length, maximum** - default `200`. Above about 200 it starts
  padding with filler sentences. Set both to the same value for a fixed
  length.

## Good to know

- Furrence2 trusts Hydra's tags: a wrong tag usually ends up in its
  caption too. Check its pieces in [Review](tab-review.md), or tune
  Hydra's Confidence on the [Hydra page](tab-settings-hydra.md).
- It's weaker than the big llama models with two or more characters
  (traits get swapped between them), with left and right, and it
  sometimes writes stock sentences like "There is no text in the image."
- The same image always gets the same caption: the order of the tags it
  gets is shuffled with the file name as the seed.

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - turning Furrence2 on.
- [Settings – Hydra](tab-settings-hydra.md) - the tags Furrence2 works from.
- [Models tab](tab-models.md) - downloading its model.

---

[← Settings – Hydra](tab-settings-hydra.md) · [Manual home](README.md) · [Settings – Debug →](tab-settings-debug.md)
