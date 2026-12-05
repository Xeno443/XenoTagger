# First run walkthrough

From a fresh install to a captioned and reviewed folder, step by step:
install llama.cpp, pick a vision model, optionally add the Hydra tagger,
start the pipeline, try one image, caption a folder, review it. It
assumes XenoTagger is installed and starts (see the main
[README](../README.md) for the setup scripts).

## 1. Launch

Run `run.cmd`. The web interface opens in your browser. On a fresh
install:

- **Single image** and **Batch processing** are greyed out - they only
  work while the pipeline runs, and nothing is set up yet. You start on
  **Review**.
- The status bar at the bottom reads `Pipeline: stopped`.

## 2. Install llama.cpp

llama.cpp's `llama-server` is the program that runs the vision models.

1. Open **Settings → [Llama](tab-settings-llama.md)**.
2. Leave **Server mode** on **Managed**.
3. Pick the build for your graphics card in the dropdown: **CUDA 13**
   for most Nvidia cards (the default), **CUDA 12** for older Nvidia
   cards or drivers, **ROCm** for AMD, **CPU only** without a usable
   GPU.
4. Click **Install llama.cpp** and wait until the line above the
   dropdown reads `Installed: ...`.

This adds a `llama` folder next to `run.cmd`.

## 3. Pick a vision model

1. Open the **[Models](tab-models.md)** tab.
2. Click a llama-server row. Not sure which? **Gemma 4 26B-A4B** is
   fast and works on most cards; see
   [Which model?](tab-models.md#which-model) for the choice and which
   quant fits your VRAM.
3. Pick a **Quant** and click **Download**. The download runs in the
   background with a progress bar; the files are several GB.
4. When it's done, the button reads **Set as active model** - click it.
   The row gets a ★ in the **A** column.

<!-- shot: firstrun-models.png - Models tab, Gemma 26B-A4B row selected, Quant chosen, button "Set as active model" (or ★ just set + infotext) -->
![Models tab with a model set as active](images/firstrun-models.png)

## 4. Optional: add Hydra (and Furrence2)

Hydra tags images with e621 tags. The tags help the vision model with
species, characters and details, and can go into the caption file
themselves. Skip this step to start with plain captions.

1. Open **Settings → [Hydra](tab-settings-hydra.md)** and click
   **Install Hydra dependencies**. It downloads several GB (PyTorch) and
   takes a while.
2. On the **Models** tab, click the Hydra row and **Download** (about
   1GB).

Furrence2, a small captioner that writes from Hydra's tags, is set up
the same way on **Settings → [Furrence2](tab-settings-furrence2.md)**.

## 5. Set up and start the pipeline

1. Open **Settings → [Pipeline](tab-settings-pipeline.md)**. It starts
   with llama-server set to **Run** and one variant, `default`, with a
   general captioning prompt.
2. If you did step 4: check **Run** in Hydra's box, and **Use tags** on
   the llama variant, so the prompt gets Hydra's tags.
3. Optionally set a **Trigger word** under **Output**. The **Preview**
   below shows what a caption file will look like.
4. Click **Start pipeline**. It saves your settings, loads Hydra (if
   set to Run) and starts llama-server with your model. The first start
   of a large model can take a minute.
5. Every light turns 🟢, the status bar reads `Pipeline: started`, and
   **Single image** and **Batch processing** can be opened.

<!-- shot: firstrun-pipeline.png - Settings → Pipeline right after Start: green lights for Hydra + llama-server, "Pipeline started: Hydra, llama-server." -->
![Settings – Pipeline after Start](images/firstrun-pipeline.png)

If a light turns 🔴 or the start fails, the reason is shown under the
buttons. More detail is in `webui\logs\app.log` and
`webui\logs\llama-server.log`.

## 6. Try one image

1. Open the **[Single image](tab-single-image.md)** tab and drop in a
   test image.
2. Click **Caption**. The line below the buttons shows which step runs.
3. One box per piece appears - Hydra's tags, the caption - and the
   **Caption file (preview)** shows the finished caption file.
4. Edit if you like, then **Save** to write `wolf.txt` and
   `wolf.xtag.json` where you choose.

If the caption is cut off, empty or takes forever, see the generation
settings on [Settings – Llama](tab-settings-llama.md) - and keep **Let
the model think before answering** off.

## 7. Caption a folder

1. Open the **[Batch processing](tab-batch-processing.md)** tab.
2. Enter a folder, or **Browse...** to it.
3. Leave **Already captioned images** on **Only add what's missing**.
4. Click **Run batch**. The preview shows each image as it's done, the
   line below the buttons the progress and the time left.

Each image gets a `wolf.xtag.json` and a `wolf.txt` next to it:

```
wolf.png
wolf.txt          <- the caption file your trainer reads
wolf.xtag.json    <- the pieces it's made from
```

Running it again later only fills in what's missing - for example
after you add a second llama variant.

## 8. Review

1. Click **Send to Review** on the Batch tab (or open
   **[Review](tab-review.md)** and **Scan** the folder).
2. Go through the images with **←** / **→** or the table.
3. Fix what's wrong in the piece boxes and click **Save**, or **Delete**
   a piece. **Recaption** captions one image again.

## Checklist

- [ ] Settings → Llama shows `Installed: ...`
- [ ] The Models tab shows a ★ on your vision model
- [ ] Settings → Pipeline: every light 🟢, status bar `Pipeline: started`
- [ ] One image captions on the Single image tab
- [ ] A folder gets `.txt` and `.xtag.json` files from Batch processing
- [ ] Review shows that folder's captions

---

[← Manual home](README.md) · [Single image tab →](tab-single-image.md)
