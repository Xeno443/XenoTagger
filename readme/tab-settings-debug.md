# Settings – Debug

Logging and the [Debuglog](tab-debuglog.md) tab.

<!-- shot: settings-debug.png - Settings → Debug: the two checkboxes with the Extended logging info text -->
![Settings – Debug](images/settings-debug.png)

The app always writes a log to `webui\logs\app.log`, started fresh on
every launch (the run before is kept as `app.previous.log`). It holds the
settings you changed from the defaults, what the pipeline runs with
(every backend's model and settings, the steps, the output settings), one
line per image with how long each step took, and at the end of a batch
the averages: seconds per image, and per step the seconds, tokens and
tok/s. Warnings and errors are always in it.

- **Enable Debuglog tab (requires app restart)** - unchecked by default.
  Shows the log (and the managed llama-server's output) live in a tab.
  Checking this box and saving does not show the tab immediately - click
  **Restart app** (bottom of the Settings page) or relaunch manually.
- **Extended logging** - unchecked by default. Adds the details to
  `app.log`: the full prompt of every llama request, how much of the
  context the prompt and the answer used, llama-server's timings, what a
  thinking model reasoned before answering, Hydra's tags with their
  confidence, and why an image was skipped or which pieces were reused.
  Applies as soon as you click Save. Turn it on to track down a problem,
  then off again - a batch writes a lot with it.

When a model thinks before it answers and uses up all its tokens doing
that, the log says so even without Extended logging, and quotes the end
of its reasoning.

The CLI doesn't use these switches: `-v` or `--debuglog <file>` turn on
the same details there.

## Related

- [Debuglog tab](tab-debuglog.md)

---

[← Settings – Furrence2](tab-settings-furrence2.md) · [Manual home](README.md) · [Debuglog tab →](tab-debuglog.md)
