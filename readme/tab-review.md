# Review tab

Goes through a folder image by image to check and correct its captions,
piece by piece, and to caption single images again. Review only reads
and writes caption files; it uses a model only when you click
**Recaption**.

Review works without a started pipeline - it's the tab you land on when
the pipeline isn't running.

![Review tab overview](images/review-overview.png)

## Folder and image

- **Directory of images** - the folder to go through. Type or paste a
  path, or click **Browse...**.
- **Scan** - reads the folder (again) and shows its first image. Runs by
  itself when you come here with **Send to Review** from the Batch tab.
- **Clear** - empties the list.
- **←** / **→** - the previous or next image. Clicking a row in the table
  at the bottom jumps to that image.

## Pieces

Every image's pieces are stored in a `.xtag.json` named after it - for
an image `wolf.png`, `wolf.xtag.json`, next to its caption file
`wolf.txt` (this page keeps using `wolf.png` as the example). For an
image with a `wolf.xtag.json`, Review shows every piece in it,
whatever made it - also pieces of variants that aren't in the pipeline
any more:

![Piece boxes with Delete and Restore](images/review-boxes.png)

- **Trigger word** - the trigger word this image's caption uses.
  Empty means none. A batch run with its trigger field filled in
  replaces it.
- One box per piece, in the same order as the lines in `wolf.txt`. The
  label says which piece it is, the model that made it and when, plus
  "(edited ...)" once you've changed it by hand. The tags box suggests
  e621 tags as you type.
- **Delete** next to a box marks that piece for deleting on **Save** (its
  label then says "deleted on Save"); **Restore** takes that back.
  Emptying a box does the same as **Delete**.
- **Caption file (preview)** - what `wolf.txt` will contain after
  saving, updated as you edit.

Deleting every piece and saving deletes `wolf.xtag.json` and `wolf.txt`,
so the image counts as new again.

An image with a `wolf.txt` but no `wolf.xtag.json` has a caption made
outside XenoTagger (by hand, another tool, v0.8): Review shows one box,
**Caption file (own caption)**, which is `wolf.txt` itself. A
`wolf.xtag.json` that can't be read (damaged, or made by a newer
XenoTagger), and two images that share their caption files (`wolf.png`
and `wolf.jpg`), are shown read-only, with the reason in the line at the
bottom.

## Save, Recaption and unsaved changes

![Unsaved changes bar](images/review-unsaved.png)

- **Save** - writes your changes to `wolf.xtag.json` and builds
  `wolf.txt` again from all its pieces, using the Output settings saved
  in Settings – Pipeline. Only what you changed is written, so a batch
  run working on the same folder in the meantime isn't overwritten.
- **Recaption** - captions this one image again with the started
  pipeline (greyed out when it isn't started): every piece the pipeline
  makes is made again and written to disk right away, the other pieces
  and the trigger word stay. Edits you haven't saved aren't saved first,
  but boxes the recaption didn't touch keep what you typed. With Hydra
  not set to Run, the tags stay too and the captions are made from them.
  An image with its own caption or an unreadable `wolf.xtag.json` isn't
  recaptioned - the line at the bottom says what to do instead (delete
  the own caption here, or use the [Tools tab](tab-tools.md)). While it runs, it turns
  into **Interrupt**.
- **Save when moving to another image** - saves your changes by itself
  when you go to another image (arrows, table, Scan, Clear, Send to
  Review). Off by default. When it's off and there are unsaved changes,
  the buttons are replaced by "Unsaved changes in wolf.png." with
  **Save** (save, then move on), **Cancel** (stay) and **Ignore** (move
  on without saving).

## File table

Every image the scan found, with its status:

| Status | Meaning |
|---|---|
| Captioned | Has a `wolf.xtag.json` with every piece the pipeline makes and a trigger word set. |
| Missing pieces | Has a `wolf.xtag.json`, but some pieces the pipeline makes aren't in it yet (or no trigger word is set). With Hydra not set to Run, missing tags count too, since they can't be made. The line at the bottom names them. An **Only add what's missing** batch run makes what it can. |
| Own caption | Only a `wolf.txt`, made outside XenoTagger. |
| Error | The last run couldn't make every piece, the `wolf.xtag.json` can't be read, or another image shares its caption files. The line at the bottom says why. |
| New | No caption files yet. |

"The pipeline" here means the pipeline as saved in Settings – Pipeline,
started or not.

## Related

- [Settings – Pipeline](tab-settings-pipeline.md) - pieces, Output settings and the caption files.
- [Batch processing tab](tab-batch-processing.md) - captions the whole folder.
- [Single image tab](tab-single-image.md) - the same boxes for an image that isn't saved yet.

---

[← Batch processing tab](tab-batch-processing.md) · [Manual home](README.md) · [Tools tab →](tab-tools.md)
