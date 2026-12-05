# Linux compatibility FAQ

XenoTagger is developed and tested on Windows. This page answers: if you
install Python yourself on Linux, run
`pip install -r webui/requirements.txt` and start `python webui/app.py`
(or `python webui/cli.py`) directly, what works? The `.bat`/`.cmd` setup
and launch scripts are Windows-only and don't count here.

## Short answer

The app itself runs: nothing in its Python code checks for Windows, file
paths are handled the portable way, and process handling and the
**Restart app** button work the same on Linux. Two things don't, and
both only concern a llama-server that XenoTagger starts itself
(**Managed** mode). **External** mode - a llama-server you start
yourself - isn't affected.

## Managed mode looks for `llama-server.exe`

The managed server is started from `llama/llama-server.exe`. A Linux
build of llama.cpp is called `llama-server`, without `.exe`, so
XenoTagger doesn't find it and says llama-server isn't installed.

## The llama.cpp installer only downloads Windows builds

The installer on Settings – Llama (and `cli.py --install-llama`) only
looks for llama.cpp's Windows downloads. llama.cpp also publishes Linux
builds, but the installer doesn't pick them, so on Linux it stops with
an error that the expected file wasn't found.

## Everything else

- **Hydra and Furrence2** - installed with the same Python that runs
  the app, and run as plain Python + PyTorch (Furrence2 in a second
  Python process). Nothing Windows-specific.
- **Browse... and Save dialogs** - these use `tkinter`, which works on
  Linux with `python3-tk` installed and a desktop session. As on
  Windows, they only work when the browser runs on the same machine as
  XenoTagger.
- **The command line** - `cli.py` works as is; its help text just shows
  Windows-style example paths.

## What to do on Linux today

- Build or download llama.cpp for Linux yourself, start `llama-server`
  with your model, and use **External** mode on
  [Settings – Llama](tab-settings-llama.md). That works fully.
- Hydra and Furrence2 work as on Windows.
- Managed mode and the llama.cpp installer stay Windows-only until the
  two points above are changed.

---

[Manual home](README.md)
