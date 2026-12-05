# Debuglog tab

The app's log and llama-server's own output, live, for troubleshooting.
Hidden by default - turn it on in [Settings – Debug](tab-settings-debug.md)
and restart the app.

<!-- shot: debuglog.png - Debuglog tab with app log lines (a batch's per-image lines) and llama-server output -->
![Debuglog tab](images/debuglog.png)

## App log

The app's log, newest line at the top - the same lines as
`webui\logs\app.log`, which is written whether or not this tab is on.
How much detail it has: **Extended logging** in
[Settings – Debug](tab-settings-debug.md).

## llama-server output

What the llama-server XenoTagger started prints (also in
`webui\logs\llama-server.log`), newest line at the top. Reads `n/a` when
XenoTagger didn't start the server (External mode, or one that was
already running) - check that server's own output instead.

## Clear

**Clear** empties both boxes and both log files.

## Related

- [Settings – Debug](tab-settings-debug.md) - the switch for this tab, and Extended logging.
- [Settings – Llama](tab-settings-llama.md) - server mode, which decides whether there's llama-server output.

---

[← Settings – Debug](tab-settings-debug.md) · [Manual home](README.md) · [CLI →](cli.md)
