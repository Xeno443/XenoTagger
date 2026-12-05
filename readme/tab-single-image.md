# Single image tab

Captions one image with the pipeline and shows every piece before
anything is written to disk. Use it to try out a model, a prompt variant
or a trigger word before running a whole folder.

The tab can only be opened while the pipeline is started and every
backend in it is running - see [Settings – Pipeline](tab-settings-pipeline.md).
Otherwise its label is greyed out, and if the pipeline stops while you're
on it, you're moved to the Review tab.

<!-- shot: single-overview.png - Single tab after a Caption with Hydra + two llama variants, all boxes filled, preview filled -->
![Single image tab with a captioned image](images/single-overview.png)

## Image

Drop an image onto the **Image** panel, or click it to pick a file. Drop
a new image onto one that's already loaded to replace it. A new image
clears the previous result.

## Caption, Interrupt and Save

- **Caption** - runs the image through every step of the started
  pipeline: the tagger first, then each captioner (every checked llama
  variant). The line below the buttons shows which step is running.
  While it runs, **Caption** turns into **Interrupt**: the first click
  stops the current caption within a moment, a second click stops the
  pipeline.
- **Save** - asks where to save the caption and writes two files there:
  `wolf.txt` (the caption file, as shown in the preview) and
  `wolf.xtag.json` (the pieces it was made from). Pick the folder the
  image lives in and give the `.txt` the image's name - the browser
  never tells the app where an uploaded image came from. An existing
  `wolf.xtag.json` there is replaced.

When it's done, the line below the buttons shows how long it took, and
for llama captions the token count and speed. If a step failed or you
interrupted it, whatever was made is still shown and can be saved.

## Trigger word, pieces and preview

<!-- shot: single-boxes.png - right column close-up: Trigger word, hydra box, two llama boxes with their labels, Caption file (preview) -->
![Trigger word, piece boxes and preview](images/single-boxes.png)

- **Trigger word** - put in front of every line of the caption file
  (if the trigger word is switched on in Settings – Pipeline's Output).
  Starts with the default from Settings – Pipeline. Empty means no
  trigger word.
- One box per piece - the tagger's tags, then one box per caption. The
  label says which piece it is, the model that made it and when, e.g.
  `llama-short · gemma-4-26B-A4B-it-UD-Q6_K_XL · 2026-12-05 15:56`.
  Every box can be edited; an edited piece gets "(edited ...)" in its
  label after saving. Empty a box to leave that piece out. The tags box
  suggests e621 tags as you type.
- **Caption file (preview)** - exactly what `wolf.txt` will contain,
  updated as you edit. How the lines are put together (tags on their own
  line or appended, separator, spaces or underscores) is set in
  Settings – Pipeline's Output.

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - what runs, the Output settings and the caption files.
- [Settings – Llama](tab-settings-llama.md) - generation settings and image resizing for llama captions.
- [Review tab](tab-review.md) - the same piece boxes, for images already on disk.

---

[← First run walkthrough](firstrun.md) · [Manual home](README.md) · [Batch processing tab →](tab-batch-processing.md)
