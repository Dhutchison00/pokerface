"""Local web server + capture loop.

GET  /                 the chart page
GET  /api/state        latest parsed table + chart (JSON)
GET  /api/config       current data folder setting + detected solver assets
GET  /api/frame.jpg    last captured frame with the OCR overlay
POST /api/config       update config.json (e.g. solver_v2_data_dir) and hot-reload
POST /api/browse-data-dir open native folder picker for the solver data folder
POST /api/select-region   opens the drag-to-select overlay, saves the region
POST /api/pause           toggle pause
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from . import actor
from . import confidence
from . import lines
from . import modes
from .cards import hole_cards_to_class, HAND_INDEX
from .overrides import Overrides
from . import reader as reader_mod
from .reader import read_table, annotate
from .spot import derive_spot
from .strategy import Engine
from .tracker import Tracker, observe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REREAD_SECS = 3.0       # a still screen is read again this often (a misread never sticks for long)
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
CONFIG = os.path.join(ROOT, "config.json")


def load_config():
    try:
        with open(CONFIG, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def ensure_config_file():
    """Create a starter config.json on first launch so users can see and edit `solver_v2_data_dir`."""
    if not os.path.exists(CONFIG):
        with open(CONFIG, "w", encoding="utf-8") as f:
            json.dump({"solver_v2_data_dir": ""}, f, indent=2)


def _read_data_dir_cfg(cfg):
    """Return `(is_explicit, value)` for the solver data folder from `config.json`."""
    if "solver_v2_data_dir" in cfg:
        return True, cfg.get("solver_v2_data_dir")
    if "data_dir" in cfg:
        return True, cfg.get("data_dir")
    return False, ""


def save_config(updates):
    """Write only these keys into config.json, keeping everything else on disk.

    Re-reads the file first, so a long-running HUD never drops keys added by hand
    (e.g. "gtopen_dir") after it started."""
    cfg = load_config()
    cfg.update(updates)
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


NO_ADVICE = {"actions": [], "freqs": None, "approx": False, "title": "Recording · advice off",
             "method": "No charts or advice while recording: the table is only read, tracked and saved"}


def _signature(spot, hero_class, hand=None):
    v = spot.get("villain") or {}
    sig = [spot.get("type"), spot.get("street"), spot.get("hero_pos"), round(spot.get("eff_bb") or 0, 1),
           v.get("pos"), v.get("bet"), spot.get("n_players"), hero_class,
           [p["pos"] for p in spot.get("behind", [])], spot.get("line")]
    if spot.get("type") == "POSTFLOP" and hand:
        # postflop advice follows the hand's actions, not just the street
        sig += [hand.get("id"), hand.get("hero"), hand.get("hero_turn"), hand.get("in_hand"),
                [(a["seat"], a["action"], a["to"]) for a in hand.get("actions", []) if a["street"] != "preflop"]]
    return json.dumps(sig)


class App:
    def __init__(self, image=None, interval=None, data_dir=None):
        self.cfg = load_config()
        self._data_dir_override = data_dir
        self._data_status_cache = (None, None)
        self.image = image
        self.interval = interval or float(self.cfg.get("interval", 0.5))
        self.engine = Engine()
        try:
            self.engine.game = modes.normalize(self.cfg.get("game"))
        except ValueError as e:
            print(f"config.json 'game' ignored: {e}", file=sys.stderr)
            self.engine.game = modes.normalize(None)
        self.overrides = Overrides(os.path.join(ROOT, "ranges"))
        self.lock = threading.Lock()
        self.paused = False
        self.version = 0
        self.state = {"status": "starting", "version": 0}
        self.frame_jpg = None
        self._pending = None
        self._accepted = None
        self._last_data = None
        self._chart_pending = False
        self._last_resolve = 0.0
        self._last_small = None
        self._last_parse_t = 0.0
        self._grabber = None
        self.selecting = False
        self.tracker = Tracker()             # the hand's action, rebuilt from every read
        self.recording = None                # folder while recording frames for the tracker's tests
        self._rec_n = 0
        self.postflop = None                 # flop solver (started on the first heads-up flop)
        self._bp_registry = None             # BlueprintRegistry shared by status display and PostflopEngine
        self._pf_seen = 0
        self.auto_act = False                # always OFF on startup; toggled manually from the HUD
        self._act_lock = threading.Lock()
        self._act_busy = False
        self._acted_key = None               # decision key already clicked; clears once hero's turn ends
        self._act_wait_since = None          # when we started waiting for a live solve on this decision
        self._last_act_t = 0.0
        self.last_action = None
        self._click_fn = None                # injectable mouse clicker for tests (None = win32_click)
        self._act_sync = False               # synchronous execution in unit tests

    # ------------------------------------------------------------ frame source
    def _frame(self):
        if self.image:
            img = cv2.imread(self.image)
            if img is None:
                raise RuntimeError(f"Can't read image {self.image}")
            return img
        region = self.cfg.get("region")
        if not region:
            return None
        if self._grabber is None:
            from .capture import Grabber
            self._grabber = Grabber()
        return self._grabber.grab(region)

    # ------------------------------------------------------------ main loop
    def loop(self):
        while True:
            t0 = time.time()
            try:
                if not self.paused and not self.selecting:
                    self.tick()
            except Exception as e:
                traceback.print_exc()
                self._publish({"status": "error", "error": f"{type(e).__name__}: {e}"}, keep_chart=True)
            # during a hand, read every 0.25s so quick bot actions land in separate frames
            interval = min(self.interval, 0.25) if self.tracker.in_hand else self.interval
            time.sleep(max(0.05, interval - (time.time() - t0)))

    def _configured_data_dir(self):
        if self._data_dir_override is not None:
            return self._data_dir_override
        _, val = _read_data_dir_cfg(self.cfg)
        return val if val is not None else ""

    def _v2_data_dirs(self):
        from . import solver_v2 as v2
        if self._data_dir_override is not None:
            extra = self._data_dir_override
            if isinstance(extra, (list, tuple)):
                raw = list(extra) + [v2._REPO_DATA_DIR]
            elif str(extra).strip():
                raw = [str(extra), v2._REPO_DATA_DIR]
            else:
                raw = [v2._REPO_DATA_DIR]
            return v2._normalize_dirs(raw, default=v2._REPO_DATA_DIR)

        explicit, extra = _read_data_dir_cfg(self.cfg)
        if extra:
            if isinstance(extra, (list, tuple)):
                raw = list(extra) + [v2._REPO_DATA_DIR]
            else:
                raw = [str(extra), v2._REPO_DATA_DIR]
            return v2._normalize_dirs(raw, default=v2._REPO_DATA_DIR)
        if os.environ.get("SOLVER_V2_DATA_DIR") or os.environ.get("HUD_DATA_DIR"):
            return v2._config_data_dirs()
        if explicit:
            return [v2._REPO_DATA_DIR]
        return v2._active_data_dirs()

    def _data_status(self):
        from . import solver_v2 as v2
        configured = self._configured_data_dir()
        dirs = self._v2_data_dirs()
        try:
            reg = self._get_bp_registry()
            entries = reg.entries
            cache_key = (json.dumps(configured, sort_keys=True), tuple(dirs), reg._dir_sig)
            if self._data_status_cache[0] == cache_key:
                return dict(self._data_status_cache[1])
            info = v2.inspect_data_dir(
                configured=configured,
                search_dirs=dirs,
                bp_entries=entries,
                turn_net_path=reg.turn_net_path,
            )
            info["config_path"] = CONFIG
            self._data_status_cache = (cache_key, info)
            return dict(info)
        except Exception:
            info = v2.inspect_data_dir(configured=configured, search_dirs=dirs)
            info["config_path"] = CONFIG
            return info

    def _ensure_solved(self):
        if self.engine.solved is None:
            from .solved import SolvedCharts
            self.engine.solved = SolvedCharts(v2_dir=self._v2_data_dirs())
        return self.engine.solved

    def _get_bp_registry(self):
        if self._bp_registry is None:
            import atexit
            from . import solver_v2 as v2
            self._bp_registry = v2.BlueprintRegistry(
                data_dir=self._v2_data_dirs(),
                turn_net_path=self.cfg.get("solver_v2_turn_net"),
                max_loaded_gb=(
                    float(self.cfg["solver_v2_max_loaded_gb"])
                    if self.cfg.get("solver_v2_max_loaded_gb") is not None
                    else None
                ),
            )
            atexit.register(self._bp_registry.close)
        return self._bp_registry

    def _blueprint_status(self, spot=None):
        g = modes.normalize(self.engine.game)
        mode = "mtt" if g["mode"] == "tournament" else "cash"
        profile = g.get("profile", "gto")
        n = int((spot or {}).get("n_players") or (8 if mode == "mtt" else 6))
        eff = float((spot or {}).get("eff_bb") or 100.0)
        rake = (float(g["rake_pct"]) / 100.0) if mode == "cash" else 0.0
        pinned = self.cfg.get("solver_v2_blueprint")
        if pinned:
            from . import solver_v2 as v2
            bp_path, _ = v2.find_best_blueprint(pinned, self.cfg.get("solver_v2_buckets"),
                                                search_dirs=self._v2_data_dirs())
            meta = v2.read_blueprint_header(bp_path, search_dirs=self._v2_data_dirs()) if bp_path else None
            return {
                "count": 1 if meta else 0,
                "files": [os.path.basename(bp_path)] if bp_path else [],
                "has_exploit": bool(meta and meta["profile"] == "exploit"),
                "has_mtt": bool(meta and meta["mode"] == "mtt"),
                "has_cash": bool(meta and meta["mode"] == "cash"),
                "selected": os.path.basename(bp_path) if bp_path else None,
                "selected_mode": meta["mode"] if meta else None,
                "selected_profile": meta["profile"] if meta else None,
                "selected_players": meta["num_players"] if meta else None,
                "selected_stack": meta["stack_bb"] if meta else None,
                "selected_buckets": meta["buckets"] if meta else None,
                "selected_iterations": meta["iterations"] if meta else None,
                "profile_matched": bool(meta and meta["profile"] == profile),
            }
        try:
            reg = self._get_bp_registry()
            return reg.status(
                mode=mode,
                profile=profile,
                num_players=max(2, n),
                stack_bb=eff,
                rake_pct=rake,
            )
        except Exception:
            return None

    def _postflop(self):
        if self.postflop is None:
            from .postflop import PostflopEngine
            self._ensure_solved()
            pinned_bp = self.cfg.get("solver_v2_blueprint")
            self.postflop = PostflopEngine(
                self.engine.solved.node,
                gtopen_dir=self.cfg.get("gtopen_dir"),
                use_v2=self.cfg.get("solver_v2_enabled"),
                v2_blueprint=pinned_bp,
                v2_buckets=self.cfg.get("solver_v2_buckets"),
                v2_turn_net=self.cfg.get("solver_v2_turn_net"),
                hu_engine=self.cfg.get("hu_postflop_engine"),
                v2_time_ms=self.cfg.get("solver_v2_time_ms", 5000),
                v2_registry=None if pinned_bp else self._get_bp_registry(),
                v2_data_dir=self._v2_data_dirs(),
                v2_max_loaded_gb=(
                    float(self.cfg["solver_v2_max_loaded_gb"])
                    if self.cfg.get("solver_v2_max_loaded_gb") is not None
                    else None
                ),
            )
        return self.postflop

    def tick(self):
        # a flop solve (or a node of it) landed since the last frame: refresh the advice
        if self.postflop is not None and self.postflop.version != self._pf_seen and not self.recording                 and self._last_data is not None and self._last_data["spot"].get("type") == "POSTFLOP":
            self._pf_seen = self.postflop.version
            self._accept(self._last_data, force=True)
        img = self._frame()
        if img is None:
            self._publish({"status": "no_region", "error": "No capture region yet: click “Select region”."},
                          keep_chart=True)
            return
        # local change detector: count pixels that changed noticeably on a thumbnail
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 220), interpolation=cv2.INTER_AREA)
        changed = True
        if self._last_small is not None and self._last_small.shape == small.shape:
            changed = int((cv2.absdiff(small, self._last_small) > 12).sum()) > 8
        self._last_small = small

        if not changed and self.image is None:
            stale = time.time() - self._last_parse_t > REREAD_SECS
            if self._pending is None and self._accepted is not None and not stale:
                # nothing new on screen: skip OCR, but upgrade a fallback chart once its solve lands
                # or re-check auto-act when waiting on a pending solve
                wait_tick = self.auto_act and self._act_wait_since is not None and time.time() - self._last_resolve > 0.5
                if (self._chart_pending and time.time() - self._last_resolve > 2) or wait_tick:
                    if self._last_data:
                        self._accept(self._last_data, force=True)
                return
            if self._pending is not None:
                # the screen held still since that read: read the settled frame again rather than
                # trust a read taken while it moved. A card's last fade-in frames look unchanged on
                # the thumbnail, and a rank read then can be wrong (a 4 read as a 10) and would stick
                # until something else moved
                self._pending = None
                return self._accept(self._parse(img, settled=True))
            # still for REREAD_SECS: read it again anyway (a new reading then settles as usual)
        data = self._parse(img)
        if self.image is not None or data["sig"] == self._accepted or \
                (self._pending is not None and data["sig"] == self._pending["sig"]):
            self._pending = None
            return self._accept(data)
        self._pending = data                # new reading, wait for one confirming frame
        self._publish({"status": "settling", "table": data["table"], "parse_ms": data["ms"]}, keep_chart=True)

    def _parse(self, img, settled=False):
        t0 = time.time()
        self._last_parse_t = t0
        lay = self.cfg.get("layout")
        st = read_table(img, lay)
        spot = derive_spot(st)
        obs = observe(st, spot)
        obs["settled"] = settled             # read once the screen stopped changing: trusted over a moving read
        hand = self.tracker.update(obs)      # every read, settled or not: bots can act between them
        # the action so far as a chart key (multiway spots): off this frame first time round, from
        # the tracked hand after that
        spot["line"] = lines.resolve(spot, hand)
        if self.recording:
            self._record(img, obs, hand)
        hc = st.hero_cards or {}
        hero_class = None
        if hc.get("complete"):
            r = hc["ranks"]
            hero_class = hole_cards_to_class(r[0], r[1], hc.get("suited"))
        frame = annotate(img, st, lay)
        h, w = frame.shape[:2]
        if w > 1100:
            frame = cv2.resize(frame, (1100, int(h * 1100 / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self.frame_jpg = buf.tobytes()
        if st.action_controls is None:
            with self._act_lock:
                self._acted_key = None
                self._act_wait_since = None
        table = {
            "blinds": [st.sb, st.bb, st.ante], "unit": st.unit, "pot": st.pot, "ocr_ms": st.ocr_ms,
            "seats": [{"idx": s.idx, "name": s.name, "present": s.present, "stack": s.stack,
                       "bet": round(s.bet, 3), "labels": s.labels, "has_cards": s.has_cards,
                       "acting": s.acting, "pos": spot.get("positions", {}).get(str(s.idx))}
                      for s in st.seats],
            "hero_cards": hc, "hero_class": hero_class, "buttons": st.hero_buttons,
            "hero_turn": bool(st.action_controls),
            "error": st.error, "ocr_device": reader_mod.OCR_DEVICE, "board": st.board, "hand": hand,
        }
        return {"spot": spot, "hc": hc, "hero_class": hero_class, "table": table,
                "controls": st.action_controls, "felt": st.felt, "bb": st.bb, "unit": st.unit, "hand": hand,
                "sig": _signature(spot, hero_class, hand), "ms": int((time.time() - t0) * 1000)}

    def _accept(self, data, force=False):
        spot, hero_class, hc = data["spot"], data["hero_class"], data["hc"]
        self._last_data = data
        if data["sig"] == self._accepted and self.image is None and not force and not                 (self._chart_pending and time.time() - self._last_resolve > 2):
            self._publish({"status": "live", "table": data["table"], "parse_ms": data["ms"]}, keep_chart=True)
            return
        if self.recording:
            # recording is advice-free: read, track and save the hand, but compute and show no
            # chart, hand advice or solver output (so it can run on real games' tables)
            self._accepted = data["sig"]
            self._chart_pending = False
            self._publish({"status": "live", "table": data["table"], "spot": spot, "chart": NO_ADVICE,
                           "hero": None, "parse_ms": data["ms"]})
            return
        if spot.get("type") == "POSTFLOP":
            # heads-up flops: solved live by GTOpen from the tracked hand (never while recording, above)
            chart = self._postflop().advise(self.tracker.state(), self.engine.game)
            self._accepted = data["sig"]
            # still solving (or waiting for preflop charts): re-advise every 2 s even if nothing moves
            self._chart_pending = bool(chart.get("pending_solver"))
            self._last_resolve = time.time()
            self._publish({"status": "live", "table": data["table"], "spot": spot, "chart": chart, "hero": None,
                           "parse_ms": data["ms"]})
            self._maybe_act(data, chart, None)
            return
        if self.tracker.in_hand:
            self._postflop().warm(self.engine.game, n_players=spot.get("n_players"), stack_bb=spot.get("eff_bb"))
        chart = self.overrides.find(spot) if spot.get("eff_bb") else None
        if chart is None:
            self._ensure_solved()
            chart = self.engine.solve(spot)
        hero = None
        if hero_class and chart.get("freqs"):
            k = HAND_INDEX.get(hero_class)
            if k is not None:
                raw = chart.get("freqs_raw") or chart["freqs"]
                hero = {"hand": hero_class, "index": k, "suit_unsure": hc.get("suited") is None,
                        "freqs": dict(zip(chart["actions"], raw[k])),
                        "ev": (chart.get("ev") or [None] * 169)[k],
                        "unreached": bool((chart.get("unreached") or [False] * 169)[k])}
                if chart.get("ev_actions"):
                    hero["ev_actions"] = dict(zip(chart["actions"], chart["ev_actions"][k]))
        self._accepted = data["sig"]
        self._chart_pending = bool(chart.get("pending_solver"))
        self._last_resolve = time.time()
        self._publish({"status": "live", "table": data["table"], "spot": spot, "chart": chart, "hero": hero,
                       "parse_ms": data["ms"], "override_errors": self.overrides.errors})
        self._maybe_act(data, chart, hero)

    def _publish(self, update, keep_chart=False):
        with self.lock:
            new = dict(self.state) if keep_chart else {}
            if "error" not in update:
                new.pop("error", None)
            new.update(update)
            new["paused"] = self.paused
            new["auto_act"] = self.auto_act
            new["last_action"] = self.last_action
            new["recording"] = {"folder": os.path.basename(self.recording), "frames": self._rec_n} \
                if self.recording else None
            new["game"] = dict(self.engine.game, label=modes.describe(self.engine.game),
                               stages={k: v[0] for k, v in modes.ICM_STAGES.items()},
                               blueprints=self._blueprint_status(new.get("spot")))
            new["data"] = self._data_status()
            new["region"] = self.cfg.get("region")
            new["image_mode"] = bool(self.image)
            # how far to trust the suggestion on screen (shown large next to it)
            try:
                new["confidence"] = confidence.rate(new.get("chart"), new.get("hero"), new.get("spot"))
            except Exception:            # a rating must never stop a state from being published
                traceback.print_exc()
                new["confidence"] = None
            new["updated"] = time.time()
            self.version += 1
            new["version"] = self.version
            self.state = _jsonable(new)

    # ------------------------------------------------------------ recorder
    def toggle_recording(self):
        """Start/stop saving every read (frame PNG + the tracker's view) to recordings/<time>/.
        Replay with: python -m preflop_hud.tracker replay recordings/<time> [--reread]"""
        if self.recording:
            folder, self.recording = self.recording, None
            res = {"recording": False, "folder": folder, "frames": self._rec_n}
        else:
            self.auto_act = False
            self.recording = os.path.join(ROOT, "recordings", time.strftime("%Y%m%d-%H%M%S"))
            os.makedirs(self.recording, exist_ok=True)
            self._rec_n = 0
            res = {"recording": True, "folder": self.recording}
        # advice goes off the moment recording starts, and comes back (re-solved) when it stops
        self._accepted = None
        if self.recording:
            self._publish({"chart": NO_ADVICE, "hero": None}, keep_chart=True)
        elif self._last_data is not None:
            self._accept(self._last_data, force=True)
        else:
            self._publish({}, keep_chart=True)
        return res

    def _record(self, img, obs, hand):
        self._rec_n += 1
        base = os.path.join(self.recording, f"{self._rec_n:05d}")
        cv2.imwrite(base + ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(_jsonable({"obs": obs, "hand": hand}), f)

    # ------------------------------------------------------------ auto-act (live hero turn only)
    @staticmethod
    def _decision_key(data):
        hand = data.get("hand") or {}
        spot = data["spot"]
        btns = tuple(sorted((data.get("controls") or {}).get("buttons", {}).keys()))
        vbet = round(float((spot.get("villain") or {}).get("bet") or 0.0), 2)
        return (hand.get("id"), spot.get("type"), spot.get("street"), spot.get("hero_pos"),
                len(hand.get("actions") or []), round(float(spot.get("pot") or 0.0), 2), vbet, btns)

    def toggle_auto_act(self, enabled=None):
        want = (not self.auto_act) if enabled is None else bool(enabled)
        if want:
            if self.recording:
                return {"ok": False, "auto_act": False, "error": "Stop recording before enabling Auto-Act"}
            if self.image is not None:
                return {"ok": False, "auto_act": False, "error": "Auto-Act is disabled in static image mode"}
            if not self.cfg.get("region"):
                return {"ok": False, "auto_act": False, "error": "Select a capture region first"}
        self.auto_act = want
        if not want:
            with self._act_lock:
                self._act_wait_since = None
        self._publish({}, keep_chart=True)
        if want and self._last_data is not None and self._last_data.get("controls"):
            self._accept(self._last_data, force=True)
        return {"ok": True, "auto_act": self.auto_act}

    def _maybe_act(self, data, chart, hero):
        if not self.auto_act or self.paused or self.recording or self.image is not None:
            return
        region = self.cfg.get("region")
        controls = data.get("controls")
        if not region or not controls:
            return
        key = self._decision_key(data)
        now = time.time()
        with self._act_lock:
            if self._act_busy or self._acted_key == key or (now - self._last_act_t) < 1.0:
                return
            elapsed = (now - self._act_wait_since) if self._act_wait_since else 0.0
            decision = actor.choose_action(data["spot"], chart, hero, self.engine.game, wait_elapsed=elapsed)
            if decision is None:
                self._act_wait_since = None
                return
            if decision.get("wait"):
                if self._act_wait_since is None:
                    self._act_wait_since = now
                return
            self._act_busy = True
            self._acted_key = key
            self._act_wait_since = None

        def _worker():
            try:
                res = actor.execute_decision(
                    decision, controls, region,
                    click_fn=self._click_fn,
                    grab_fn=self._frame,
                    felt=data.get("felt"),
                    bb=data.get("bb"),
                    unit=data.get("unit", "BB"),
                    should_continue=lambda: self.auto_act and not self.paused and not self.recording,
                )
            except Exception as e:
                traceback.print_exc()
                res = {"ok": False, "reason": f"{type(e).__name__}: {e}", "clicks": 0}
            with self._act_lock:
                self._act_busy = False
                self._last_act_t = time.time()
                if res.get("aborted"):
                    self._acted_key = None
            self.last_action = {
                "t": time.time(),
                "ok": bool(res.get("ok")),
                "action": res.get("action") or decision.get("action"),
                "target_bb": res.get("target_bb"),
                "actual_bb": res.get("actual_bb"),
                "clicks": res.get("clicks", 0),
                "summary": decision.get("summary") or "",
                "reason": res.get("reason") or "",
            }
            self._publish({}, keep_chart=True)

        if self._act_sync:
            _worker()
        else:
            threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------ game mode
    def set_game(self, update):
        """Switch tournament/cash, GTO/Exploit profile, or ICM stage; saved in config.json and applied at once."""
        game = modes.normalize(dict(self.engine.game, **(update or {})))
        self.engine.game = game
        self.cfg["game"] = {k: v for k, v in game.items()}
        save_config({"game": self.cfg["game"]})
        data = self._last_data
        if self.postflop is not None and self.tracker.in_hand:
            sp = (data or {}).get("spot") or {}
            self.postflop.warm(self.engine.game, n_players=sp.get("n_players"), stack_bb=sp.get("eff_bb"))
        if data is not None:
            self._accepted = None             # the chart depends on the mode: re-solve the current spot
            self._accept(data, force=True)
        else:
            self._publish({}, keep_chart=True)
        return {"ok": True, "game": game, "label": modes.describe(game),
                "blueprints": self._blueprint_status((data or {}).get("spot"))}

    # ------------------------------------------------------------ data folder config
    def get_config_status(self):
        data = self._data_status()
        return {
            "ok": True,
            "solver_v2_data_dir": data["configured"],
            "config_path": CONFIG,
            "data": data,
            "blueprints": self._blueprint_status((self._last_data or {}).get("spot")),
        }

    def set_data_dir(self, value):
        """Set `solver_v2_data_dir` in config.json and hot-reload blueprints, preflop charts, and postflop engine."""
        from . import solver_v2 as v2

        def _strip_quotes(s):
            s = str(s).strip()
            if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
                s = s[1:-1].strip()
            return s

        if value is None:
            cleaned = ""
            check_entries = []
        elif isinstance(value, (list, tuple)):
            cleaned_list = [_strip_quotes(x) for x in value if _strip_quotes(x)]
            cleaned = cleaned_list
            check_entries = list(cleaned_list)
        elif isinstance(value, str):
            cleaned = _strip_quotes(value)
            if not cleaned:
                check_entries = []
            elif os.pathsep in cleaned:
                check_entries = [_strip_quotes(p) for p in cleaned.split(os.pathsep) if _strip_quotes(p)]
            else:
                check_entries = [cleaned]
        else:
            raise ValueError("solver_v2_data_dir must be a folder path string or list of paths")

        for raw_entry in check_entries:
            resolved = v2._clean_dir_entry(raw_entry)
            if not resolved or not os.path.isdir(resolved):
                raise ValueError(f"Folder not found: {raw_entry}")

        self._data_dir_override = None
        self.cfg["solver_v2_data_dir"] = cleaned
        save_config({"solver_v2_data_dir": cleaned})

        dirs = self._v2_data_dirs()
        v2.set_data_dirs(dirs)
        if self.engine.solved is not None:
            self.engine.solved.v2_charts.set_dirs(dirs)
        if self._bp_registry is not None:
            self._bp_registry.set_dirs(dirs, turn_net_path=self.cfg.get("solver_v2_turn_net"))
        if self.postflop is not None:
            old_pf = self.postflop
            self.postflop = None
            try:
                old_pf.close()
            except Exception:
                pass
        self._data_status_cache = (None, None)

        data = self._last_data
        if data is not None:
            self._accepted = None
            self._accept(data, force=True)
        else:
            self._publish({}, keep_chart=True)
        return self.get_config_status()

    def browse_data_dir(self):
        cur = self._configured_data_dir()
        init_dir = ""
        if isinstance(cur, str) and cur.strip():
            init_dir = cur.strip()
        elif isinstance(cur, (list, tuple)) and cur:
            init_dir = str(cur[0]).strip()
        cmd = [sys.executable, "-m", "preflop_hud.folder_select"]
        if init_dir:
            cmd += ["--initial", init_dir]
        try:
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        except Exception as e:
            return {"ok": False, "error": f"Folder picker failed: {e}"}
        if out.returncode != 0:
            err = out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "folder picker crashed"
            return {"ok": False, "error": err}
        try:
            res = json.loads(out.stdout.strip()) if out.stdout.strip() else {}
        except ValueError:
            return {"ok": False, "error": "folder picker returned invalid output"}
        if not res or res.get("cancelled") or not res.get("path"):
            return {"ok": False, "cancelled": True}
        return {"ok": True, "path": res["path"]}

    # ------------------------------------------------------------ region picker
    def select_region(self):
        self.selecting = True
        try:
            out = subprocess.run([sys.executable, "-m", "preflop_hud.region_select"], cwd=ROOT,
                                 capture_output=True, text=True, timeout=300)
            if out.returncode != 0:
                print(out.stderr, file=sys.stderr)
                return {"ok": False, "error": out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "picker crashed"}
            data = json.loads(out.stdout.strip()) if out.stdout.strip() else {}
            if not data or data.get("cancelled"):
                return {"ok": False, "cancelled": True}
            self.cfg["region"] = data
            save_config({"region": data})
            self._accepted = self._pending = self._last_small = None
            self.image = None
            return {"ok": True, "region": data}
        finally:
            self.selecting = False


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(os.path.join(WEB, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif path == "/api/state":
                with app.lock:
                    body = json.dumps(app.state).encode()
                self._send(200, body, "application/json")
            elif path == "/api/config":
                body = json.dumps(_jsonable(app.get_config_status())).encode()
                self._send(200, body, "application/json")
            elif path == "/api/frame.jpg":
                if app.frame_jpg:
                    self._send(200, app.frame_jpg, "image/jpeg")
                else:
                    self._send(404, b"no frame yet", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            # only accept requests from our own page
            origin = self.headers.get("Origin", "")
            if origin and not origin.startswith(("http://127.0.0.1", "http://localhost")):
                return self._send(403, b"forbidden", "text/plain")
            path = self.path.split("?")[0]
            if path == "/api/select-region":
                res = app.select_region()
                self._send(200, json.dumps(res).encode(), "application/json")
            elif path == "/api/pause":
                app.paused = not app.paused
                app._publish({"status": "paused" if app.paused else "live"}, keep_chart=True)
                self._send(200, json.dumps({"paused": app.paused}).encode(), "application/json")
            elif path == "/api/record":
                self._send(200, json.dumps(app.toggle_recording()).encode(), "application/json")
            elif path == "/api/auto-act":
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                res = app.toggle_auto_act(body.get("enabled") if "enabled" in body else None)
                self._send(200, json.dumps(res).encode(), "application/json")
            elif path == "/api/game":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    res = app.set_game({k: body[k] for k in ("mode", "profile", "icm_stage") if k in body})
                    self._send(200, json.dumps(res).encode(), "application/json")
                except (ValueError, TypeError) as e:
                    self._send(400, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")
            elif path == "/api/config":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("JSON object expected")
                    if "solver_v2_data_dir" in body:
                        res = app.set_data_dir(body["solver_v2_data_dir"])
                    elif "data_dir" in body:
                        res = app.set_data_dir(body["data_dir"])
                    else:
                        raise ValueError("Missing 'solver_v2_data_dir' field")
                    self._send(200, json.dumps(_jsonable(res)).encode(), "application/json")
                except (ValueError, TypeError) as e:
                    self._send(400, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")
            elif path == "/api/browse-data-dir":
                res = app.browse_data_dir()
                self._send(200, json.dumps(res).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    return H


def serve(port=8765, image=None, open_browser=True, interval=None, data_dir=None):
    ensure_config_file()
    app = App(image=image, interval=interval, data_dir=data_dir)
    threading.Thread(target=app.loop, daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://127.0.0.1:{port}/"
    print(f"Preflop HUD running at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
