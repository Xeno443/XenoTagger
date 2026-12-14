# Tools tab

Maintenance for a folder's caption files: import captions made outside
XenoTagger, rewrite the caption files, remove pieces, fix unreadable
files, and prepare a dataset for passing on. Tools never uses a model
and works without a started pipeline. Its buttons are greyed out while
a caption job runs (Single image, Batch processing, Recaption).

**Make a backup of the folder first.** Every tool changes or deletes
files, and there's no undo.

## How a tool runs

1. Fill in **Directory of images** at the top - type or paste a path, or
   click **Browse...**. Every section works on this folder.
2. Click the section's button. XenoTagger first checks what it would
   do and asks in a popup, for example *"Import 41 captions in
   D:\datasets\wolf?"*, with the images it skips and why.
3. **OK** runs it, **Cancel** changes nothing. When there's nothing to
   do, there's no popup - the line at the bottom says why.

The line at the bottom shows the result. Images that share their caption
files with another image (`wolf.png` and `wolf.jpg`) are always skipped.

## Import captions

Turns `.txt` captions made outside XenoTagger (by hand, another tool,
an older dataset) into caption jsons, so their tags can be used and
kept. Only images with a `wolf.txt` and no `wolf.xtag.json` are imported.

- The caption is read as tags, separated by commas or line breaks.
  Duplicates are dropped. The tags become the image's tag piece (shown
  as model "imported" in Review).
- **First tag is the trigger word** - the first tag becomes the image's
  trigger word instead. Off: the trigger word stays unset, so the next
  **Only add what's missing** batch run sets it from its trigger field.
- `wolf.txt` is then written again from the new `wolf.xtag.json` with
  the Output settings (Settings – Pipeline), e.g. underscores or spaces.

The import expects clean tag lists. A caption written as sentences would
be cut into "tags" at every comma.

To caption imported images without making new tags, set Hydra not to
Run in Settings – Pipeline: the captioners then use the tags in each
image's `wolf.xtag.json`. See
[Images that already have captions](tab-settings-pipeline.md#images-that-already-have-captions).

## Re-render captions

Rewrites every `wolf.txt` from its `wolf.xtag.json` with the Output
settings - for example after changing the separator or the tag style.
No model is used.

- **New trigger word** - when filled in, becomes every image's trigger
  word first. Empty: each image keeps its own.

Images whose last run had an issue are skipped - they have no
`wolf.txt` on purpose until the issue is fixed.

## Remove pieces

Removes pieces from every `wolf.xtag.json` and rewrites `wolf.txt`.
A `wolf.xtag.json` left without pieces is deleted together with its
`wolf.txt`, so the image counts as new.

- **Remove** - what to remove:
  - **Pieces the current pipeline doesn't make** - everything the
    pipeline as saved in Settings – Pipeline wouldn't make, e.g. the
    captions of a variant you deleted. With Hydra not set to Run, the
    tags are kept, since the captioners use them.
  - One kind of piece, e.g. `llama-long` - the list shows every piece
    found in the folder.

## Scan and fix issues

- **Scan** - lists, at the bottom:
  - `wolf.xtag.json` files that can't be read (damaged, or made by a
    newer XenoTagger),
  - images whose last run had an issue, with the issue - caption them
    again in Review or with a batch run,
  - images sharing their caption files with another image - rename one,
  - how many images have their own caption (use **Import captions**).
- **Delete unreadable jsons** - deletes the `wolf.xtag.json` files that
  can't be read. `wolf.txt` stays, so the image then has its own
  caption, which can be imported.

## Hand on a dataset

Deletes every `wolf.xtag.json` in the folder and keeps the images and
`wolf.txt` files - for passing a dataset to someone who only needs the
captions. The popup says how many images would end up without a caption
(the ones whose last run had an issue).

## Related

- [Review tab](tab-review.md) - check and fix captions image by image.
- [Batch processing tab](tab-batch-processing.md) - caption a whole folder.
- [Settings – Pipeline](tab-settings-pipeline.md) - Output settings and where tags come from.

---

[← Review tab](tab-review.md) · [Manual home](README.md) · [Models tab →](tab-models.md)
