# Settings – Pipeline

The pipeline decides what happens to an image when you caption it: which
tagger and captioners run, and how their output is put together into the
caption file a trainer reads. [Single image](tab-single-image.md),
[Batch processing](tab-batch-processing.md) and the [command line](cli.md)
all caption through the pipeline. [Review](tab-review.md) works without
it, except for **Recaption**.

This is the first Settings sub-tab.

![Settings – Pipeline](images/settings-pipeline.png)

## How a caption is made

Take an image called `wolf.png` as the example (this page keeps using
it; your images' files are named after them the same way). For
`wolf.png`, the tagger (Hydra) runs first. Then the captioners write
their captions: llama-server one per checked variant (each variant is a
named prompt, e.g. `long` and `short`), Furrence2 always just one. Each
result - the tags and every caption - is a **piece**. The pieces are stored in `wolf.xtag.json`, and `wolf.txt` is
put together from them:

```
wolf.png
  1. Hydra                 -> piece "hydra"        (tags)
  2. llama-server "long"   -> piece "llama-long"   (gets the tags)
  3. llama-server "short"  -> piece "llama-short"  (gets the tags)
  4. Furrence2             -> piece "furrence2"    (gets the tags)
        |
        v
  wolf.xtag.json (every piece) -> wolf.txt
```

`wolf.txt` with the trigger word `wolfy` and tags on their own line:

```
wolfy, A grey anthropomorphic wolf with a bushy tail stands upright in a sunlit forest clearing ...
wolfy, An anthro wolf with grey fur standing among trees.
wolfy, A grey wolf stands in a forest, smiling.
wolfy, anthro, wolf, solo, standing, forest, smiling, grey fur
```

One line per caption is what trainers like OneTrainer expect when they
pick a random line per epoch. Every line has to describe the image
correctly on its own.

## Starting and stopping

- **Start pipeline** - loads every backend set to **Run**. It saves
  pending Settings changes first. If one backend fails to load, the ones
  already loaded are unloaded again, so it's all or nothing.
- **Stop pipeline** - unloads them again. A llama-server this session
  didn't start (External mode, or one that was already running) is left
  running.
- **Restart pipeline** - Stop, then Start. Use it after changing settings.
- **Start pipeline at launch** - starts the pipeline when the app opens.

Single image and Batch processing can only be used while the pipeline is
started and every backend in it is running. Otherwise you land on Review.

A started pipeline keeps the settings it was started with. When you save
a change while it runs, you get "Restart the pipeline to apply them";
nothing is stopped for you.

Each backend's box has a light:

- 🟢 running
- 🟡 set up, not running
- 🔴 something is missing (model, install) and **Run** is disabled, or it
  stopped unexpectedly. A crash during a Batch run stops the batch.

**Interrupt** (on Single, Batch and Review): the first click stops after
the current step (llama-server stops mid-caption within a moment). A
second click stops the pipeline.

Backends load in a fixed order: Hydra and Furrence2 first, llama-server
last. llama-server's GPU layers default to "auto", so it fits itself into
whatever VRAM the others left free, with the rest on the CPU.

## Backends

There's one box per backend, in this order: Hydra, llama-server,
Furrence2. **Run** includes it in the pipeline. Each backend's own
settings stay on its own Settings sub-tab.

- **Hydra** (tagger) - e621 tags. At most one tagger runs. Its tags go to
  every captioner that uses them, exactly as Hydra's own settings filter
  them. See [Settings – Hydra](tab-settings-hydra.md). Not set to Run,
  Hydra isn't loaded at all, and the captioners get the tags already in
  each image's `wolf.xtag.json` instead (from earlier runs, typed in, or
  imported) - a note under the buttons says so. An image without tags
  then fails the steps that need them, and Single image asks you to type
  the tags in.
- **llama-server** (captioner) - a vision model. Its **variants** are
  named prompts: each variant with **Enable** checked writes its own
  caption, so one image can get a long, a medium and a short caption.
  **Use tags** gives the prompt the image's tags - Hydra's, or with Hydra
  off the ones in its json. The tags go where the prompt says `{tags}`;
  checking **Use tags** on a prompt without it puts this sentence in front
  of the prompt: `Reference tags for this image, predicted automatically
  and possibly wrong: {tags}.` Unchecking removes that sentence again. If
  you wrote `{tags}` into your own wording, edit the prompt to remove it.
  **Add variant** adds a row, **Remove** deletes one. See
  [Settings – Llama](tab-settings-llama.md).
- **Furrence2** (captioner) - writes one caption from the image and its
  tags, so it always needs tags. With Hydra off it can't tell which tag
  is the species, so its prompt gets no species line. Its caption length
  is on its own sub-tab. See [Settings – Furrence2](tab-settings-furrence2.md).

Variant names become part of the piece names (`llama-long`), so they're
adjusted when you save: lowercase, every character other than letters,
digits, `-` and `_` becomes `_`, and a name that's already taken gets
`_2`, `_3`... For example "My Variant" is saved as `my_variant`. The
message after saving says which names were adjusted. Renaming a variant
makes its pieces new ones - the old pieces stay until you remove them.
Anything that keeps the pipeline from starting is listed under the
buttons with a ⚠.

## Output

How the pieces are written into `wolf.txt`. The **Preview** at the bottom
shows the result with made-up captions and tags.

- **Trigger word at the start of every line** and **Trigger word** - the
  word put in front of every line, unless the line already starts with
  it. The trigger word also prefills the trigger field on Single and
  Batch, so leave it empty unless every dataset uses the same one.
- **Tag handling**:
  - "On their own line" - the tags are one more line, as in the example
    above.
  - "Appended to every caption" - every caption line ends with the tags:
    `wolfy, A grey wolf stands in a forest, smiling. anthro, wolf, solo, ...`
  - "Not written (only fed to captioners)" - the tags only go into the
    prompts. Useful for a model you train without tags.
- **Tag separator** - what goes between tags, `, ` by default.
- **Tag style** - `grey fur` or `grey_fur`.

Output settings never need the models again. They're applied whenever
`wolf.txt` is written, which happens when a run writes the image or you
save it in Review.

## The caption files

For `wolf.png`:

- `wolf.xtag.json` - the trigger word and every piece. Each piece keeps
  its text, the model that made it, when it was made, and for
  llama-server the prompt. A piece you edited by hand gets "edited". If
  the last run couldn't finish the image, the reason is stored here too.
- `wolf.txt` - always put together from every piece in the json, in a
  fixed order: llama-server's variants in the order of the variant list,
  then Furrence2, then the tags (as set in Output). This is the only file
  a trainer reads. When the Output settings make nothing from the pieces
  (e.g. only tags, with Tag handling "Not written"), there's no
  `wolf.txt` at all - never an empty one - and Review says "Empty
  result". The tags stay in the json.

Every piece in the json ends up in `wolf.txt`, including pieces of a
variant you have since removed or unchecked. To get rid of those lines,
delete the piece in [Review](tab-review.md).

A `wolf.txt` without a json was written outside the pipeline (by hand,
another tool, or XenoTagger v0.8). Batch and Review's **Recaption**
always leave such images alone, and a damaged json too - the [Tools tab](tab-tools.md)
takes care of them. If `wolf.png` and `wolf.jpg` are in the same folder,
they would share their caption files, so both are skipped until one is
renamed.

## Images that already have captions

Batch processing's **Already captioned images** setting, or
`--existing` on the command line:

| Choice | `--existing` | What happens |
|---|---|---|
| Only add what's missing | `missing` (default) | Only pieces the image doesn't have yet are made, for example a variant you just added. Nothing is overwritten; complete images are skipped. |
| Redo this pipeline's pieces, keep the others | `redo` | Everything the pipeline makes is made again. Other pieces in the json stay. |

Where the tags come from:

| | Hydra set to Run | Hydra not set to Run |
|---|---|---|
| Only add what's missing | Tags in the json are used; an image without tags gets Hydra's. | Tags in the json are used; an image without tags fails the steps that need them. |
| Redo this pipeline's pieces | Hydra makes new tags, replacing the old ones. | Tags in the json are used (new captions, same tags); without tags, as on the left. |

The trigger field: filled in, it becomes every image's trigger word.
Empty, "missing" keeps each image's own and "redo" removes it.

If a step fails, the pieces that worked are kept and the reason is stored
in the json, but no `wolf.txt` is written. The next "missing" run makes
only what failed. An interrupted "missing" run keeps what it made so
far; "redo" leaves the image as it was.

## Example setups

**Tags only.** Run Hydra only. `wolf.txt` is the tag line, with the
trigger word in front.

**Several caption lengths.** Run Hydra and llama-server with three
variants, each with `{tags}`, and tag handling "On their own line". Put
the tags first in the prompt and give word counts; "long" and "short"
alone tend to come out the same length. A simple starting point:

| Variant | Prompt |
|---|---|
| `long` | `Reference tags for this image, predicted automatically and possibly wrong: {tags}. Describe the image in one paragraph of 150 to 200 words. Do not list the tags. Avoid meta phrases like "This image shows".` |
| `medium` | `Reference tags ...: {tags}. Describe the image in about 80 words. ...` |
| `short` | `Reference tags ...: {tags}. Describe the image in one sentence of at most 30 words. ...` |

The tags help the model with details it would miss, but they can be
wrong, and the model will often repeat a wrong tag.

**Recommended prompts for large models** (tested with Gemma 4 31B on a
furry style dataset - for other content, change "anthro furry image" and
the fur sentence). They leave the art style out on purpose: for a style
LoRA, what every image shares but no caption names is what the LoRA
learns, tied to the trigger word.

`long`:

```
Reference tags for this image, predicted automatically and possibly wrong: {tags}. Write a long descriptive caption of about 150 to 200 words for this anthro furry image as a single paragraph in a straightforward tone. Start with the character's species and what they are doing. Describe the species, body, fur colors and markings, hair, facial expression, pose, clothing, objects and setting, and quote any visible text exactly. For the fur, name the main colors and distinctive markings such as spots or stripes, but do not describe the white underside or countershading. Do not count fingers or toes. Put the framing into the sentence about the pose, in plain terms such as close-up, upper body, full body, from the side, from behind or from below, for example "shown full body, she sits upright". Do not mention the frame, the center or the composition, and do not use film terms like medium shot or camera angle. Do not describe the art style, medium, rendering, line work or shading, and do not use words like illustration, drawing, digital art or cartoon. Only mention what is there: never say that something is absent, missing or not visible. If there is nudity or sexual activity, describe it explicitly and precisely, without euphemism. Use the reference tags to identify the species and to name known characters, but do not list the tags and do not mention anything from them that you cannot clearly see. Only describe what is clearly visible, do not guess. Do not mention the mood or feeling of the image. Do not start with meta phrases like "This image shows". Do not use markdown.
```

`medium`:

```
Reference tags for this image, predicted automatically and possibly wrong: {tags}. Write a medium-length descriptive caption of about 80 words for this anthro furry image as a single paragraph in a straightforward tone. Start with the character's species and what they are doing. Describe the species, body, fur colors, facial expression, pose, clothing, main objects and setting, and quote any prominent visible text exactly. For the fur, name the main colors and distinctive markings such as spots or stripes, but do not describe the white underside or countershading. Do not count fingers or toes. Put the framing into the sentence about the pose, in plain terms such as close-up, upper body, full body, from the side, from behind or from below, for example "shown full body, she sits upright". Do not mention the frame, the center or the composition, and do not use film terms like medium shot or camera angle. Do not describe the art style, medium, rendering, line work or shading, and do not use words like illustration, drawing, digital art or cartoon. Only mention what is there: never say that something is absent, missing or not visible. If there is nudity or sexual activity, describe it explicitly and precisely, without euphemism. Use the reference tags to identify the species and to name known characters, but do not list the tags and do not mention anything from them that you cannot clearly see. Only describe what is clearly visible, do not guess. Do not mention the mood or feeling of the image. Do not start with meta phrases like "This image shows". Do not use markdown.
```

`short`:

```
Reference tags for this image, predicted automatically and possibly wrong: {tags}. Write a short caption of one sentence, at most 30 words, for this anthro furry image in a straightforward tone, naming the species or character, the main action or pose, and the most important clothing or objects. Do not describe the art style or medium, and do not use words like illustration, drawing, digital art or cartoon. Only mention what is there, never what is absent. If there is nudity or sexual activity, state it explicitly. Use the reference tags to identify the species and to name known characters, but do not list the tags. Only describe what is clearly visible. Do not start with meta phrases like "This image shows". Do not use markdown.
```

What the extra rules are for - each fixes something that showed up in
every caption, which a LoRA would learn as part of the style:

- "Never say that something is absent" - without it, captions end with
  "There is no text in the image."
- Framing in the pose sentence - asked for on its own, the model writes
  "The camera angle is a medium shot ..." into every caption; told only
  where not to put it, it moves the same sentence elsewhere.
- "Start with the character's species ..." - otherwise every caption
  opens alike ("A digital illustration depicts ...", "A full body view
  shows ...").
- "Do not count fingers or toes" - e621 tags like "5 fingers" turn into
  "showing five fingers on each hand".

For a character LoRA it's the other way round: describe the art style
(so it stays changeable) and leave out what the character always looks
like.

**Captions without tags in the file.** As above, but tag handling "Not
written": the tags still help the prompts, and `wolf.txt` only has
captions.

**Small and fast.** Hydra and Furrence2, no llama-server. Both are small
enough for most GPUs, but Furrence2 takes Hydra's tags almost as they
are, wrong ones included.

## Related

- [Settings – Llama](tab-settings-llama.md) / [Settings – Hydra](tab-settings-hydra.md) / [Settings – Furrence2](tab-settings-furrence2.md) - each backend's own settings.
- [Models tab](tab-models.md) - which model llama-server runs.
- [Review tab](tab-review.md) - edit or delete pieces image by image.
- [Batch processing tab](tab-batch-processing.md) - caption a whole folder.

---

[← Models tab](tab-models.md) · [Manual home](README.md) · [Settings – Llama →](tab-settings-llama.md)
