# Settings – API (remote control)

The API lets a script, another program or an AI assistant control
XenoTagger: start the pipeline, caption one image or a folder, change
settings, edit captions like in Review, run the Tools. It does the same
things as the buttons in the web interface, through the same code.

It works like the `--api` of Stable Diffusion web UIs (A1111, Forge): the
running app answers HTTP requests with JSON.

## Turning it on

1. Settings – **API**: check **Enable API (requires app restart)**.
2. Optional: an **API key**. With a key, every request has to send it.
   Without one, any program on this PC can use the API. Type one into
   **New API key** or click **Generate key** (a long random key - the
   safer choice), copy it into your scripts, then Save. XenoTagger only
   keeps a fingerprint of it (a salted hash), never the key itself, so
   it can't show it to you again: the page only says whether a key is
   set. Forgot it? Generate a new one. **Remove the key on Save** turns
   it off. Key changes apply on Save, no restart needed.
3. Optional: **Allow changing settings through the API**. Off (the
   default), the API works with the settings you saved - it can start
   the pipeline, caption, edit captions and run the Tools, but it can't
   change the settings or the active model. Applies on Save, no restart
   needed. The settings on the API page itself can never be changed
   through the API.
4. Optional: **Allow model downloads through the API**. Off (the
   default), the API can list the models but not download any. Applies
   on Save.
5. Optional: **Allow installing/removing software components through
   the API**. Off (the default), the API can see what's installed but
   can't install or reinstall llama.cpp, Hydra's or Furrence2's packages.
   Applies on Save.
6. **Save settings**, then **Restart app**.

The status bar then shows `API: on (this PC)`. The API lives on the
app's own address, under `/xtapi/v1/`:

    http://127.0.0.1:7901/xtapi/v1/status

**`http://127.0.0.1:7901/xtapi/docs`** lists every route with its
fields, and lets you try them in the browser.

Only programs on the same PC can reach the API, unless you turn on
network access (below). Web pages open in your browser can't use it:
requests coming from a web page on another site are refused.

## Network access and HTTPS

In the **Network** part of Settings – API. Both need **Restart app**.

- **Listen on the network**: other machines can use the API too, at this
  PC's name or address (Settings – API lists them, e.g.
  `http://192.168.1.20:7901/xtapi/v1`). Only while an API key is set:
  without one the app stays on this PC, and if you remove the key while
  it runs, other machines are refused again. The web page itself always
  stays on this PC - other machines get a short "only available on the
  PC it runs on" message for it. The first time, Windows may ask whether
  Python may use the network: allow it for your private network.
  Without HTTPS the traffic, the key included, isn't encrypted - fine for
  testing at home, not on a network you don't trust.
- **Use HTTPS**: encrypts the traffic - the web page's too, its address
  becomes `https://127.0.0.1:7901`. Click **Make certificate** first: it
  makes a self-signed certificate for this PC (with the openssl that
  comes with the portable install) and shows its fingerprint. Browsers
  warn once that they don't know the certificate - that's expected for
  a self-signed one. Scripts either skip the certificate check (Python
  `requests`: `verify=False`, curl: `-k`, PowerShell:
  `-SkipCertificateCheck`) or compare the fingerprint. A new certificate
  needs Restart app.

**If other machines can't connect** although Settings – API says "on the
network": it's usually the Windows firewall. Windows doesn't always ask
when the app starts listening, and then quietly blocks the port.

1. Check that the app listens: in a command prompt, `netstat -an |
   findstr 7901` should show `0.0.0.0:7901 ... LISTENING`.
2. Check that Windows sees your network as **Private** (Settings –
   Network & internet – your connection). On a **Public** network the
   rule below doesn't apply.
3. Look for an old **Block** rule for `python.exe` in "Windows Defender
   Firewall with Advanced Security" – Inbound Rules, and delete it.
4. Allow the port for private networks - in a command prompt started
   with "Run as administrator":

       netsh advfirewall firewall add rule name="XenoTagger 7901" dir=in action=allow protocol=TCP localport=7901 profile=private

If something doesn't work - no key, no or a broken certificate, the app
can't start with them - XenoTagger starts anyway, on this PC only, and
tells you why: a message, the status bar (`network settings not used`)
and the **Right now** line on Settings – API. It never falls back to the
network without HTTPS when you asked for HTTPS. Your saved settings stay
as they are, so the next start tries again.

## How it behaves

- **One job at a time**, shared with the web interface. While a caption
  job or a Tools run is going (started from the API or from a tab), a
  second one is refused with status `409` and a message saying what's
  running. Requests aren't queued: try again later.
- **The pipeline isn't started for you.** Captioning needs a started
  pipeline, like the Single and Batch tabs. Start it with
  `POST /xtapi/v1/pipeline/start`. It uses the saved settings.
- **API jobs show in the web interface**: in the status bar, and the
  tabs' Run buttons are disabled meanwhile. The tab's **Interrupt**
  button works on them too (Single image for `caption`, Review for
  `caption-file`, Batch for `batch`).
- **Errors** come back as `{"detail": "what went wrong"}` with a status
  code: `400` wrong request, `401` key missing or wrong, `403` not from
  this PC, or changing settings or downloading isn't allowed, `404` file, folder or route not found, `409` busy, or the
  pipeline isn't in the right state, `429` too many requests.
- **Spam protection**: more than about 10 requests per second (30 at
  once) get `429`. Checking a batch's progress once a second is fine.
- File and folder paths are paths on this PC, as you'd type them into
  the web interface.
- **Logging**: every API call gets a line in `webui\logs\app.log`: what
  was called, from where, and what came back, e.g.
  `API: POST /xtapi/v1/batch from 127.0.0.1 -> 202 (6 images, mode missing)`.
  Repeated progress checks with the same answer, and "too many requests"
  refusals, aren't written every time. With **Extended logging**
  (Settings – Debug) the full request and answer are logged too, without
  image data and without the API key.

With a key set, send it in one of these headers:

    Authorization: Bearer <key>
    X-API-Key: <key>

## The routes

All routes are under `/xtapi/v1`. Bodies are JSON.

### Status and pipeline

| Route | What it does |
|---|---|
| `GET /status` | Version; the pipeline's state (`stopped`, `starting`, `started`, `stopping`), its lights, crashed backends, whether it needs a restart to apply saved settings, and what it runs; the running job; what the saved settings would run, with any problems that stop a start. |
| `POST /pipeline/start` | Settings – Pipeline's **Start**, with the saved settings. Returns when it's done (loading a model can take a minute): `ok`, `message`, and every progress line. |
| `POST /pipeline/stop` | **Stop**. |
| `POST /pipeline/restart` | **Restart**: applies changed settings. When the saved settings can't start (e.g. a variant name with a space), it's refused before anything is stopped. |

Start, stop and restart are refused while a job runs.

### Captioning

| Route | What it does |
|---|---|
| `POST /caption` | Like the **Single image** tab: one image, nothing written. Body: `image_path` *or* `image_base64` (the file's bytes), optional `tags` (comma-separated, used instead of Hydra's, like the Tags box; needed when Hydra isn't set to Run), optional `trigger`. Returns `status` (`done`, `failed` when a step failed, `interrupted`), `pieces` (each with `text`, `made`, `model`), `text` (the caption file as the Output settings put it together), `errors`. |
| `POST /caption-file` | Like Review's **Recaption**: one image on disk, writes `wolf.xtag.json` and `wolf.txt`. Body: `image_path`, `mode` (`redo`, the default: remake this pipeline's pieces, keep the others; or `missing`), optional `trigger_word` (left out: the image's own trigger is kept). Images with their own caption file, unreadable caption jsons and images sharing their name with another (`wolf.png` + `wolf.jpg`) are refused, as in Review. Only image types Batch and Review use (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) - the same goes for `review/image`. |
| `POST /batch` | Like **Batch processing**: a whole folder, in the background. Body: `directory`, `mode` (`missing`, the default, or `redo`), optional `trigger_word` (left out: the saved default; `""`: keep each image's in `missing`, remove it in `redo`). Answers at once, with status `202` and the batch's state. |
| `GET /batch?since=N` | The running or last batch: `state` (`running`, `done`, `stopped`, `error`); `total` and `processed` images; when it has ended, the counts `done` (captioned), `skipped`, `failed`, `own_captions` (skipped because they have their own caption file, counted in `skipped` too) and `conflicts` (images skipped because another one has the same name); `current` image and its `stage` (step) while running; the summary `message`; and the per-image `results` (`index`, `image`, `status`, `text`, `detail`) from number `N` on - pass how many you already have. |
| `POST /interrupt` | The running job's **Interrupt**: the first call stops softly (`stopping`), a second one stops the pipeline (`aborting`). `idle` when nothing runs. |

### Settings and models

| Route | What it does |
|---|---|
| `GET /settings` | Every saved setting, with the names `settings.json` uses (the key's fingerprint `api_key_hash` only as `***` when one is set). |
| `POST /settings` | Only with **Allow changing settings through the API** on (else `403`). Changes and saves the settings you send: `{"trigger_word": "wolfy", "temperature": 0.4}`. Only values the Settings page allows are accepted (the same ranges and choices as its sliders, fields and lists); nothing is saved if one is wrong. The model is set with `models/active`, not here, and the API page's own settings can't be changed. You can send back everything `GET /settings` returned, with your changes. Like **Save settings**, a started pipeline keeps the settings it started with: `restart_pipeline_needed` says when it needs a restart, `restart_app_needed` lists settings that only apply after **Restart app**, `renamed_variants` the variant names that were made valid on saving (as Save settings does: `My Variant` becomes `my_variant`), and `plan_problems` what would stop the pipeline from starting with them (saved anyway, as on the Pipeline page). Refused while a job runs. An open web page shows the new values after a reload. |
| `GET /models` | The **Models** tab's rows per backend, with each row's options (llama: Quant and mmproj). |
| `POST /models/active` | **Set as active** - only with **Allow changing settings through the API** on. Body: `backend`, `key` (a row's key), optional `values` (the options, in order; left out: their defaults). |
| `POST /models/download` | **Download**: queues what the row still needs. Only with **Allow model downloads through the API** on. |
| `GET /downloads` | The download in progress (bytes so far) and what's queued. |
| `GET /backends` | Per backend: whether its software is installed, an install in progress (llama: bytes so far) or the last one's result, and what still stops it from running (`setup_problem` - e.g. a model to download). |
| `POST /backends/{id}/install` | The backend's **Install** button on its Settings page, in the background (answers `202`; progress: `GET /backends`): `llama` installs or reinstalls llama.cpp (body `{"choice": "cuda-12"}` picks the build, left out: the installed one; not while llama-server runs), `hydra` and `furrence2` their Python packages (several GB with torch; Hydra only when they're missing). Models are downloads (`models/download`). Only with **Allow installing/removing software components through the API** on; refused while a job runs. |
| `POST /backends/llama/install/abort` | **Abort install** (llama.cpp only). |

A fresh install can go from nothing to a running pipeline through the
API: `POST /backends/{id}/install` for each backend you use, the models
with `models/download` (and `models/active` for llama), then
`pipeline/start` - `GET /status`' `saved_plan` lists what's still
missing.

### Review

| Route | What it does |
|---|---|
| `GET /review/scan?directory=...` | Every image in the folder with its status: Captioned, Missing pieces, Own caption, Error, New. |
| `GET /review/image?path=...` | One image as Review shows it: `kind` (`json`, `own` for a caption file without a json, `broken`/`conflict` for read-only ones), trigger, pieces with their details, the last run's issue, what's missing, and the caption file's text. |
| `POST /review/image` | Review's **Save**. Body: `path`, `pieces` (`{"llama-long": "new text"}`; `""` or `null` deletes a piece, pieces left out stay), optional `trigger` (left out: unchanged; `""`: removed). For an image without a json: `text`, its new caption file. |

### Tools

| Route | What it does |
|---|---|
| `GET /tools/scan?folder=...` | **Scan and fix issues**' report. |
| `POST /tools/{name}` | Runs a tool: `import` (Import captions), `rerender` (Rewrite .txt files), `remove` (Remove pieces), `broken` (Delete unreadable jsons), `handon` (Hand on a dataset). Body: `folder`, `apply`, and the tool's options: `first_is_trigger`, `overwrite`, `delete_txt` (import), `new_trigger` (rerender), `which` (remove: a piece id, or `*not-made*` for every piece the saved settings don't make). |

The Tools change files: with `apply` left out (or `false`) a tool only
says what it would do, the same summary the web interface shows in its
confirmation popup. Send `"apply": true` to run it. **Make a backup
first!**

## Examples

PowerShell:

```powershell
$api = "http://127.0.0.1:7901/xtapi/v1"
Invoke-RestMethod "$api/pipeline/start" -Method Post
Invoke-RestMethod "$api/batch" -Method Post -ContentType "application/json" `
    -Body '{"directory": "D:\\dataset\\images"}'
Invoke-RestMethod "$api/batch"
```

curl:

```
curl -X POST http://127.0.0.1:7901/xtapi/v1/caption -H "Content-Type: application/json" -d "{\"image_path\": \"D:/dataset/wolf.png\"}"
```

Python (only the standard library):

```python
import json, time, urllib.request

API = "http://127.0.0.1:7901/xtapi/v1"

def call(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

call("/pipeline/start", {})
call("/batch", {"directory": r"D:\dataset\images"})
results = []
while True:
    b = call(f"/batch?since={len(results)}")
    results += b["results"]
    if b["state"] != "running":
        break
    time.sleep(2)
print(b["message"])
```

Captioning one image can take a while with large models: give requests
to `caption` and `caption-file` a long timeout.

## Related

- [CLI](cli.md) - caption a folder from the command line, without the web interface running.
- [Settings – Pipeline](tab-settings-pipeline.md)

---

[Manual home](README.md)
