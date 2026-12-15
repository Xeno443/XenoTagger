"""Process-wide app config shared by every tab. current_cfg is REBOUND
(not mutated in place) by Save settings, the Models tab's "Set as active
model" and Review's "Save when moving" checkbox, so always read it as `state.current_cfg` at call time - a
`from ui.state import current_cfg` would freeze whatever it was at import.
"""

from __future__ import annotations

import threading

from core import config as config_mod
from core.config import AppConfig

current_cfg: AppConfig = config_mod.load()

# Guards the read-modify-write of current_cfg + config_mod.save() in
# save_settings_ui(), models_action_ui() and Review's _save_on_move_ui() -
# the only places that mutate current_cfg wholesale. Without it, two overlapping saves (e.g.
# two browser tabs) could each read a stale current_cfg and the second
# write would silently clobber fields the first one just changed. Plain
# Lock, not RLock like the session/operation locks - neither function calls back into
# itself or the other while already holding it, so there's no reentrancy
# need.
config_lock = threading.Lock()

# How app.main launched this run (the API's network settings apply only
# at launch): whether the API listens on the network, whether it's HTTPS,
# the addresses to reach it at, and why a saved network setting couldn't
# be used this run ("" = all as saved). Settings -> API shows it.
launch_info: dict = {"listen": False, "https": False, "urls": [], "problem": ""}
