# Batch processing tab

Captions every image in a folder with the pipeline. For each image it
writes two files next to it, named after the image - for an image
`wolf.png`, for example, `wolf.xtag.json` (the pieces) and `wolf.txt`
(the caption file). See [the caption files](tab-settings-pipeline.md#the-caption-files).
This page keeps using `wolf.png` as the example.

The tab can only be opened while the pipeline is started and every
backend in it is running - see [Settings – Pipeline](tab-settings-pipeline.md).

![Batch processing tab during a run](images/batch-overview.png)

## Folder, trigger word and already captioned images

- **Directory of images** - the folder to caption. Type or paste a path,
  or click **Browse...**. Subfolders are not included. PNG, JPG, JPEG,
  WEBP and BMP images are captioned.
- **Trigger word** - starts with the default from Settings – Pipeline.
  Filled in, it becomes the trigger word of every image in the run.
  Empty, **Only add what's missing** keeps each image's own trigger word
  and **Redo this pipeline's pieces** removes it.
- **Already captioned images** - what to do with images that already
  have pieces. Always starts on the first choice:
  - **Only add what's missing** - makes only the pieces an image doesn't
    have yet: a new image, a variant you added since, a piece that
    failed last time, a run you interrupted. Nothing that's there is
    overwritten. Images that are complete are skipped.
  - **Redo this pipeline's pieces, keep the others** - makes every piece
    of the current pipeline again and keeps pieces made by something
    that isn't in the pipeline any more.

  Whether the tags are made again depends on Hydra: set to **Run**, it's
  part of the pipeline, so "Redo" gives new tags too. Not set to Run, the
  tags already in each image's `wolf.xtag.json` are used as they are - so
  "Redo" with Hydra off gives new captions from the same tags. An image
  without tags then fails the steps that need them. More detail:
  [images that already have captions](tab-settings-pipeline.md#images-that-already-have-captions).

  An image with a `wolf.txt` but no `wolf.xtag.json` has a caption made
  outside XenoTagger (by hand, another tool, XenoTagger v0.8) and is
  always skipped - the summary at the end counts them. An image whose
  `wolf.xtag.json` can't be read isn't captioned either, and counts as
  failed, so it stands out. The [Tools tab](tab-tools.md) takes care of
  both.

Two images with the same name and different extensions (`wolf.png` and
`wolf.jpg`) would share their caption files, so both are skipped - rename
one of them.

## Run batch and Interrupt

- **Run batch** - starts the run. While it runs, it turns into
  **Interrupt**: the first click stops the current caption within a
  moment and ends the run, a second click stops the pipeline. With
  **Only add what's missing**, the pieces already made for the
  interrupted image are kept; "Redo" leaves that image as it was.
- **Send to Review** - opens the [Review](tab-review.md) tab on the same
  folder. Works any time the folder exists, also during or without a
  run.

If one step fails on an image (a caption cut off, a backend error), the
pieces that worked are kept, the problem is noted in its
`wolf.xtag.json`, and no `wolf.txt` is written for it. The next
**Only add what's missing** run makes just what failed. If a backend
stops unexpectedly, the run stops.

## Progress

- **Preview**, **Last file processed**, **Last caption created** - the
  most recent image the pipeline worked on and its caption (or why it
  wasn't captioned). Skipped images don't show up here.
- The line below the buttons shows the current image and step, how many
  images are done, the average time per image, the estimated time left
  and, for llama captions, the average speed in tokens per second. When
  the run ends it shows how many images were captioned, skipped and
  failed, and a pop-up says the same - also when you're on another tab.

`webui\logs\app.log` gets one line per image with the time of each step,
and the averages per step at the end - see
[Settings – Debug](tab-settings-debug.md).

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - what runs, the Output settings and the caption files.
- [Review tab](tab-review.md) - check and correct the results.
- [CLI](cli.md) - the same batch run without the web interface.

---

[← Single image tab](tab-single-image.md) · [Manual home](README.md) · [Review tab →](tab-review.md)
