#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#
# bline-models.py - the model picker behind `scripts/bline-ctl.sh models`. Python 3 standard library only.
#
#   scripts/bline-ctl.sh models list   [--all] [--json] [--models-dir DIR]
#   scripts/bline-ctl.sh models info ID [--tier auto|SUBFOLDER] [--json] [--models-dir DIR]
#   scripts/bline-ctl.sh models install ID [--tier auto|SUBFOLDER] [--with ADDONS] [--engram-tables DIR]
#                                          [--yes] [--dry-run] [--json] [--models-dir DIR] [--model-dir DIR]... [--no-serve]
#   scripts/bline-ctl.sh models set-engram-dir DIR
#   scripts/bline-ctl.sh models get-engram-dir [--json]
#
# It reads scripts/data/models-catalog.json and asks scripts/bline_models_lib.py what this box has and whether each
# model fits it (detection and the fit matrix live in that library; this file is the front end and the dispatch).
# `install` refuses a model (or explicit unified GPU tier) that does not fit this box before anything is downloaded,
# then hands the work to the appropriate backend: scripts/install.sh for B-Line pre-baked Qwen4/Qwen3.8 variants,
# scripts/install-ds41.sh for DeepSeek-V4.1-Flash, `hf download --include "<Subfolder>/*"` for B-Line Unified Flagship
# Hubs (Choose-Your-Own-Adventure GPU tier + modular add-ons), or scripts/download-model.sh for upstream checkpoints.
# Exit codes: 0 finished (a dry run counts), 1 the model/tier does not fit this box or the child command failed,
# 2 bad arguments (unknown id/tier/add-on, no catalog/library, no terminal to confirm on). It never touches an API key.
import argparse
import importlib.util
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True                      # no scripts/__pycache__ left in the repo tree
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LIB_PATH = os.path.join(HERE, "bline_models_lib.py")
CATALOG_PATH = os.path.join(HERE, "data", "models-catalog.json")
INSTALL_SH = os.path.join(HERE, "install.sh")
INSTALL_DS41_SH = os.path.join(HERE, "install-ds41.sh")
DOWNLOAD_SH = os.path.join(HERE, "download-model.sh")
START_SERVER = "scripts/start-server.sh"            # printed for the user to run, never run from here
ID_RE = re.compile(r"^[a-z0-9-]+$")                 # a catalog id, the shape bline-ctl.sh passes as <id>
MIRROR_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)?$")   # Hugging Face repository id
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SUBFOLDER_RE = re.compile(r"^[A-Za-z0-9._-]+$")
BADGES = {"fits": "fits", "fits-slower": "fits (slower)", "needs-disk": "needs disk", "does-not-fit": "does not fit"}
PREFIX = {"ok": "  ok    ", "warn": "  warn  ", "info": "        ", "plan": "  + ", "stop": "  STOP  "}
GROUPS = (("unified_hf", "B-Line Unified Flagship Hubs (choose your GPU tier + optional add-ons)"),
          ("bline_install_sh", "B-Line installer models (scripts/install.sh builds and serves them)"),
          ("ds41_iq", "DeepSeek (scripts/install-ds41.sh: our compact quant + DeepSeek's Engram tables, 4 cards)"),
          ("upstream_download", "Upstream Xenithium checkpoints (scripts/download-model.sh fetches them)"))


def say(kind, msg=""):
    print(PREFIX[kind] + msg)                        # the same prefixes scripts/install.sh prints


def err(msg):
    sys.stdout.flush()                                    # the lines above belong before this one, also in a pipe
    print("bline-models: %s" % msg, file=sys.stderr)


def die(msg, code=2):
    err(msg)
    raise SystemExit(code)


def _validate_path_str(val, label):
    if not isinstance(val, str) or not val.strip():
        die("%s must be a non-empty path" % label, 2)
    if any(c in val for c in "\x00\n\r"):
        die("%s contains invalid control characters" % label, 2)
    return os.path.abspath(os.path.expanduser(val.strip()))


def settings_path():
    """Global user settings file (~/.bline/settings, overridable via BLINE_SETTINGS_FILE for tests)."""
    override = os.environ.get("BLINE_SETTINGS_FILE", "").strip()
    if override:
        if any(c in override for c in "\x00\n\r"):
            die("BLINE_SETTINGS_FILE contains invalid control characters", 2)
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(os.path.expanduser("~"), ".bline", "settings")


def load_settings():
    """Read global ~/.bline/settings (supports JSON object or simple key=value lines)."""
    path = settings_path()
    try:
        raw = open(path, encoding="utf-8").read().strip()
    except OSError:
        return {}
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items() if isinstance(k, str)}
    except ValueError:
        pass
    out = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k:
            out[k] = v
    return out


def save_settings(data):
    """Atomically save ~/.bline/settings with 0700 parent dir and 0600 file permissions."""
    path = settings_path()
    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o700, exist_ok=True)
    try:
        os.chmod(parent, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".settings-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_lib():
    """scripts/bline_models_lib.py by path: the repo rule for a sibling script (importlib, never a plain import)."""
    if not os.path.isfile(LIB_PATH):
        die("no %s next to this script; the model picker needs its library" % LIB_PATH)
    spec = importlib.util.spec_from_file_location("bline_models_lib", LIB_PATH)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    missing = [n for n in ("detect_hardware", "detect_installed_models", "evaluate_fit") if not callable(getattr(lib, n, None))]
    if missing:
        die("%s does not define %s" % (LIB_PATH, ", ".join(missing)))
    return lib


def load_catalog():
    """(catalog, entries) from scripts/data/models-catalog.json, checked only enough to fail loudly."""
    try:
        with open(CATALOG_PATH, encoding="utf-8") as fh:
            catalog = json.load(fh)
    except OSError as e:
        die("cannot read the model catalog %s: %s" % (CATALOG_PATH, e.strerror or e))
    except ValueError as e:
        die("the model catalog %s is not valid JSON: %s" % (CATALOG_PATH, e))
    entries = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(entries, list) or not entries:
        die('%s has no "models" list' % CATALOG_PATH)
    ids = [e.get("id") for e in entries if isinstance(e, dict)]
    if len(ids) != len(entries) or len(set(ids)) != len(ids) or not all(ID_RE.match(i or "") for i in ids):
        die("%s has ids that are missing, repeated, or not [a-z0-9-]" % CATALOG_PATH)
    return catalog, entries


def find(entries, model_id):
    for entry in entries:
        if entry.get("id") == model_id:
            return entry
    die("no model %r in the catalog. Valid ids: %s" % (model_id, ", ".join(sorted(str(e.get("id")) for e in entries))))


def call(fn, **kwargs):
    """Call a detector with the keyword arguments it declares. One that declares none reads the BLINE_* hooks itself,
    so leaving out what it does not take is safe, and a value we do not have is not passed at all."""
    kwargs = {k: v for k, v in kwargs.items() if v}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def hardware(lib, models_dir):
    """What this box has. --models-dir is exported as $MODELS_DIR, the folder download-model.sh and the detector look
    at, whether or not the detector takes it as an argument."""
    if models_dir:
        os.environ["MODELS_DIR"] = models_dir
    hw = call(lib.detect_hardware, models_root=models_dir, bline_home=os.environ.get("BLINE_HOME"))
    return hw if isinstance(hw, dict) else {}


def installed_map(lib, models_dir):
    """{folder: state} of what is already on disk. The library may answer with a mapping of folder -> state, or with
    a list of states that name their own folder."""
    got = call(lib.detect_installed_models, models_root=models_dir, bline_home=os.environ.get("BLINE_HOME"))
    pairs = (list(got.items()) if isinstance(got, dict)
             else [(None, row) for row in (got if isinstance(got, list) else [])])
    view = {}
    for folder, row in pairs:
        if isinstance(row, str):
            folder, row = row, {"installed": True}
        if not isinstance(row, dict):
            continue
        name = row.get("local_dir_name") or row.get("id") or row.get("name") or folder
        if name:
            view[str(name)] = {"installed": bool(row.get("installed", True)), "active": bool(row.get("active")),
                               "path": str(row.get("path") or row.get("dir") or "")}
    return view


class Installed(dict):   # what evaluate_fit() is handed as `installed`: false when none of the model is on disk, so
                         # `if installed:` and `installed["installed"]` in the library read the same
    def __bool__(self): return bool(self.get("installed"))


def state_of(entry, view):
    for key in (entry.get("local_dir_name"), entry.get("id"), entry.get("preset")):
        if key and str(key) in view:
            return Installed(view[str(key)])
    return Installed({"installed": False, "active": False, "path": ""})


def fit_of(lib, entry, hw, state):
    """The library's verdict for one entry, called in the documented order (entry, hw, installed)."""
    fn = lib.evaluate_fit
    try:
        wanted = len([p for p in inspect.signature(fn).parameters.values() if p.kind is not inspect.Parameter.VAR_POSITIONAL])
    except (TypeError, ValueError):
        wanted = 3
    got = fn(entry, hw, state) if wanted >= 3 else fn(entry, hw)
    if not isinstance(got, dict):
        return {"status": "unknown", "recommended_tp": None, "max_copies": 0, "reasons": [str(got)], "notes": []}
    return got


def card_summary(hw):
    """'2 x Arc Pro B70 (32 GB)': the cards found, grouped by model."""
    counts, order = {}, []
    for card in hw.get("cards") or []:
        if not isinstance(card, dict):
            continue
        name = str(card.get("model") or card.get("name") or "card")
        vram = card.get("card_vram_gib", card.get("vram_gib"))
        if vram and "GB" not in name:
            name += " (%d GB)" % int(vram)
        if name not in counts:
            counts[name], order = 1, order + [name]
        else:
            counts[name] += 1
    return ", ".join("%d x %s" % (counts[n], n) for n in order) if order else "no supported Intel Arc card"


def banner(hw):
    ram = hw.get("ram_total_gib")
    if ram is None:
        ram = hw.get("ram_available_gib")
    disk = hw.get("disk_free_gib")
    return "Detected: %s, %s RAM, %s free disk" % (card_summary(hw), "%s GiB" % ram if ram is not None else "?",
                                                   "%s GiB" % disk if disk is not None else "?")


def group_of(entry):
    mode = entry.get("install_mode")
    if mode in dict(GROUPS):
        return mode
    return "bline_install_sh" if entry.get("tier") == "bline" else "upstream_download"


def sizes(entry):
    dl, disk = entry.get("download_gib"), entry.get("disk_need_gib")
    dl = "?" if dl is None else dl
    disk = "?" if disk is None else disk
    return "%s%s GB download, %s GB on disk" % ("~" if entry.get("download_gib_approx") and dl != "?" else "", dl, disk)


def card_line(entry):
    supported = entry.get("cards_supported") or []
    span = ", ".join(str(s) for s in supported) if supported else "?"     # not a range: 1, 2 and 4 is not 1-4
    ram = entry.get("ram_gib_by_tp") or {}
    floor = ", ".join("%s GiB on %s card%s" % (v, k, "" if k == "1" else "s") for k, v in sorted(ram.items()))
    vram_map = entry.get("min_vram_per_card_gib_by_tp") or {}
    distinct_vram = set(vram_map.values())
    if len(distinct_vram) > 1:
        vram_str = ", ".join("%s GB on %s card%s" % (v, k, "" if k == "1" else "s") for k, v in sorted(vram_map.items())) + " min VRAM"
    else:
        vram_str = "%s GB min per card" % entry.get("min_vram_per_card_gib", "?")
    line = "cards %s supported, %s recommended, %s" % (
        span, entry.get("cards_recommended", "?"), vram_str)
    return line + ("; RAM floor %s" % floor if floor else "")


def speed_lines(entry):
    measured = entry.get("measured_speeds") or {}
    out = ["measured %s: %s" % (k.replace("_", " "), v) for k, v in measured.items() if k != "source" and v]
    if measured.get("source"):
        out.append("source: %s" % measured["source"])
    return out


def _card_vram_gib(card):
    if not isinstance(card, dict):
        return 0
    return int(card.get("card_vram_gib", card.get("vram_gib", 0)) or 0)


def _tier_viable_tps(tier, hw):
    """Sorted list of TP values supported by `tier` that the detected cards can run."""
    cards = hw.get("cards") or []
    min_vram = int(tier.get("min_vram_per_card_gib", 0) or 0)
    vram_by_tp = tier.get("min_vram_per_card_gib_by_tp") or {}
    supported = sorted({int(t) for t in (tier.get("cards_supported") or [1]) if int(t) > 0})
    viable = []
    for t in supported:
        need_v = int(vram_by_tp.get(str(t), min_vram) or min_vram)
        elig_t = [c for c in cards if _card_vram_gib(c) >= need_v]
        if len(elig_t) >= t:
            viable.append(t)
    eligible = [c for c in cards if _card_vram_gib(c) >= min_vram]
    return viable, len(eligible), min_vram, supported


def _validate_subfolder(name, label):
    if not isinstance(name, str) or not SUBFOLDER_RE.match(name):
        die("invalid subfolder %r in catalog (%s)" % (name, label), 2)
    return name


def select_unified_tier(entry, hw, requested="auto"):
    """Pick the best matching GPU tier subfolder (or validate an explicit `--tier`).
    Returns (tier_dict, tp_int_or_None, reason_str_or_None)."""
    tiers = entry.get("tiers") or []
    if not isinstance(tiers, list) or not tiers:
        die("unified hub %s defines no GPU tiers in the catalog" % entry.get("id"), 2)
    for t in tiers:
        _validate_subfolder(t.get("subfolder"), "%s tier" % entry.get("id"))
    req = (requested or "auto").strip()
    if req.lower() == "auto":
        for tier in tiers:
            viable, _n, _v, _sup = _tier_viable_tps(tier, hw)
            if viable:
                return tier, max(viable), None
        return None, None, "no GPU tier of %s fits %s" % (entry.get("id"), card_summary(hw))
    # Explicit tier lookup by tier id (exact match) or subfolder (case-insensitive).
    # When multiple hardware tiers share a subfolder (e.g. INT4-Main pure-VRAM vs Hybrid),
    # prefer the first matching tier viable on `hw`.
    matches = [
        tier for tier in tiers
        if req.lower() in (str(tier.get("subfolder", "")).lower(), str(tier.get("id", "")).lower())
    ]
    if not matches:
        seen_sub = []
        for t in tiers:
            s = str(t.get("subfolder"))
            if s not in seen_sub:
                seen_sub.append(s)
        die("unknown tier %r for %s. Valid tiers: %s" % (req, entry.get("id"), ", ".join(seen_sub)), 2)
    for tier in matches:
        viable, _n_elig, _min_vram, _supported = _tier_viable_tps(tier, hw)
        if viable:
            return tier, max(viable), None
    chosen = matches[-1]
    _viable, n_elig, min_vram, supported = _tier_viable_tps(chosen, hw)
    need_c = min(supported) if supported else 1
    vram_by_tp = chosen.get("min_vram_per_card_gib_by_tp") or {}
    need_v = int(vram_by_tp.get(str(need_c), min_vram) or min_vram)
    reason = "tier %s needs at least %d x %d GB card%s (found %d eligible; %s)" % (
        chosen["subfolder"], need_c, need_v, "" if need_c == 1 else "s", n_elig, card_summary(hw))
    return chosen, None, reason


def resolve_unified_addons(entry, with_raw):
    """Parse `--with` add-on specs (comma-separated, repeatable, `all`, `none`) against catalog."""
    catalog_addons = entry.get("addons") or []
    for a in catalog_addons:
        _validate_subfolder(a.get("subfolder"), "%s addon" % entry.get("id"))
    tokens = []
    for item in (with_raw or []):
        for piece in str(item).split(","):
            piece = piece.strip()
            if piece:
                tokens.append(piece)
    if not tokens:
        return []
    if any(t.lower() == "none" for t in tokens):
        if len(tokens) > 1:
            die("--with none cannot be combined with other add-ons", 2)
        return []
    if any(t.lower() == "all" for t in tokens):
        return list(catalog_addons)
    selected = []
    seen = set()
    for tok in tokens:
        match = None
        for a in catalog_addons:
            if tok.lower() in (str(a.get("id", "")).lower(), str(a.get("subfolder", "")).lower()):
                match = a
                break
        if match is None:
            valid = ", ".join(str(a.get("id")) for a in catalog_addons) or "(none)"
            die("unknown add-on %r for %s. Valid add-ons: %s (or all, none)" % (tok, entry.get("id"), valid), 2)
        if match["id"] not in seen:
            seen.add(match["id"])
            selected.append(match)
    return selected


def plan_unified_hf(entry, tier, tp, addons, models_dir, engram_dir=None):
    """Build exact `hf download --include ...` argv and zero-flag `bline-server` launch command."""
    repo = entry.get("repo")
    folder = entry.get("local_dir_name") or (repo or "").rsplit("/", 1)[-1]
    if not isinstance(repo, str) or not REPO_RE.match(repo):
        die("the catalog's repo for %s is not a Hugging Face repository id" % entry.get("id"))
    if not isinstance(folder, str) or not NAME_RE.match(folder):
        die("the catalog's model folder for %s is not a single folder name" % entry.get("id"))
    tier_sub = _validate_subfolder(tier.get("subfolder"), "%s tier" % entry.get("id"))
    root = models_dir or os.environ.get("MODELS_DIR") or os.path.expanduser("~/models")
    target_dir = os.path.join(root, folder)

    includes = [tier_sub]
    seen_inc = {tier_sub}
    dl_gib = float(tier.get("download_gib") or 0)
    disk_need_gib = float(tier.get("disk_need_gib") or dl_gib)
    for addon in addons:
        sub = _validate_subfolder(addon.get("subfolder"), "%s addon" % entry.get("id"))
        if sub not in seen_inc:
            seen_inc.add(sub)
            includes.append(sub)
            add_sz = float(addon.get("download_gib") or 0)
            dl_gib += add_sz
            disk_need_gib += add_sz

    hf_argv = ["hf", "download", repo]
    for sub in includes:
        hf_argv += ["--include", "%s/*" % sub]
    hf_argv += ["--local-dir", target_dir]

    # Exact zero-flag `bline-server` launch command (v1.5.2 auto-enables --drafter 1 / --vision 1)
    env_parts = []
    extra_env = tier.get("extra_env") or {}
    for k in sorted(extra_env):
        env_parts.append("%s=%s" % (k, shlex.quote(str(extra_env[k]))))
    if tp and tp > 1:
        env_parts.append("ZE_AFFINITY_MASK=%s" % ",".join(str(i) for i in range(int(tp))))

    srv_argv = [
        "build/bline-server",
        "--model", os.path.join(target_dir, tier_sub),
        "--tp", str(tp or 1),
        "--kv", str(tier.get("kv") or "int4"),
        "--context", str(tier.get("context") or 131072),
        "--graphs", "1",
    ]
    needs_engram = False
    for addon in addons:
        flag = addon.get("server_flag")
        sub = addon.get("subfolder")
        if flag:
            srv_argv += [flag, os.path.join(target_dir, sub)]
        if addon.get("needs_engram_tables"):
            needs_engram = True
    engram_placeholder = False
    if needs_engram:
        if engram_dir:
            srv_argv += ["--engram-tables", engram_dir]
        else:
            srv_argv += ["--engram-tables", "<ENGRAM_TABLES_DIR>"]
            engram_placeholder = True

    launch_cmd = (" ".join(env_parts) + " " if env_parts else "") + " ".join(shlex.quote(a) for a in srv_argv)
    return {
        "repo": repo,
        "target_dir": target_dir,
        "tier": tier_sub,
        "tier_label": tier.get("label", tier_sub),
        "tp": int(tp or 1),
        "addons": [a["id"] for a in addons],
        "includes": ["%s/*" % s for s in includes],
        "download_gib": round(dl_gib, 1),
        "disk_need_gib": round(disk_need_gib, 1),
        "hf_argv": hf_argv,
        "hf_cmd": " ".join(shlex.quote(a) for a in hf_argv),
        "launch_argv": srv_argv,
        "launch_cmd": launch_cmd,
        "needs_engram_tables": needs_engram,
        "engram_tables_dir": engram_dir,
        "engram_placeholder": engram_placeholder,
    }


def payload(entry, state, fit):
    """One model as the picker reports it (the shape /ui/api/models serves too).
    Never includes local filesystem paths (verified by tests/install/test-models.py)."""
    out = dict(entry)
    out.update(fit=fit, installed=bool(state.get("installed")), active=bool(state.get("active")))
    return out


def print_row(entry, state, fit, hw=None):
    status = str(fit.get("status"))
    say("ok" if status == "fits" else "stop" if status == "does-not-fit" else "warn",
        "%-14s %s  %s" % (BADGES.get(status, status), entry.get("id"), entry.get("name", "")))
    if group_of(entry) == "unified_hf":
        tiers = entry.get("tiers") or []
        addons = entry.get("addons") or []
        rec_tier, rec_tp, _ = select_unified_tier(entry, hw or {}, "auto")
        rec_str = ("%s (tp %d)" % (rec_tier["subfolder"], rec_tp)) if rec_tier else "none on this box"
        say("info", "    %d GPU tiers (recommended: %s); optional add-ons: %s" % (
            len(tiers), rec_str, ", ".join(a["id"] for a in addons) or "none"))
    else:
        say("info", "    %s; %s" % (sizes(entry), card_line(entry)))
    for line in speed_lines(entry):
        say("info", "    %s" % line)
    if status != "fits":
        for reason in list(fit.get("reasons") or [])[:1]:
            say("info", "    %s" % reason)
    if state.get("installed") or state.get("active"):
        say("info", "    %s%s" % ("installed + active" if state.get("active") else "installed",
                                  " (%s)" % state["path"] if state.get("path") else ""))


def cmd_list(args, lib, catalog, entries):
    hw = hardware(lib, args.models_dir)
    view = installed_map(lib, args.models_dir)
    rows = []
    for entry in entries:
        state = state_of(entry, view)
        rows.append((entry, state, fit_of(lib, entry, hw, state)))
    shown = [r for r in rows if args.all or r[2].get("status") != "does-not-fit"]
    if args.json:
        print(json.dumps({"credit": catalog.get("credit"), "hardware": hw, "all": bool(args.all),
                          "models": [payload(e, s, f) for e, s, f in shown]}, indent=2))
        return 0
    print(banner(hw))
    print()
    modes = [m for m, _ in GROUPS] + [m for m in dict.fromkeys(group_of(e) for e in entries) if m not in dict(GROUPS)]
    for mode in modes:
        group = [r for r in shown if group_of(r[0]) == mode]
        if not group:
            continue
        say("info", dict(GROUPS).get(mode, mode))
        for entry, state, fit in group:
            print_row(entry, state, fit, hw=hw)
        print()
    hidden = len(rows) - len(shown)
    if hidden:
        say("info", "%d model(s) do not fit this box and stay hidden: `models list --all` shows them anyway." % hidden)
    return 0


def cmd_info(args, lib, catalog, entries):
    entry = find(entries, args.id)
    hw = hardware(lib, args.models_dir)
    state = state_of(entry, installed_map(lib, args.models_dir))
    fit = fit_of(lib, entry, hw, state)
    is_unified = group_of(entry) == "unified_hf"
    rec_tier, rec_tp, rec_reason = (select_unified_tier(entry, hw, getattr(args, "tier", "auto") or "auto")
                                    if is_unified else (None, None, None))
    if args.json:
        out = dict(payload(entry, state, fit), hardware=hw)
        if is_unified:
            out["recommended_tier"] = rec_tier["subfolder"] if rec_tier else None
            out["recommended_tier_tp"] = rec_tp
        print(json.dumps(out, indent=2))
        return 0
    status = str(fit.get("status"))
    print("%s - %s" % (entry.get("id"), entry.get("name", "")))
    for label, value in (("variant", entry.get("variant")), ("tier", entry.get("tier")), ("arch", entry.get("arch")),
                         ("preset", entry.get("preset")), ("model folder", entry.get("local_dir_name")),
                         ("repository", entry.get("repo")), ("drafter", entry.get("drafter_repo")),
                         ("manifest", entry.get("manifest")), ("licence", entry.get("license_note"))):
        if value:
            say("info", "%-13s %s" % (label + ":", value))
    say("info", "%-13s %s" % ("size:", sizes(entry)))
    say("info", "%-13s %s" % ("cards:", card_line(entry)))
    for line in speed_lines(entry):
        say("info", "    %s" % line)
    if is_unified:
        print()
        say("info", "GPU tiers (--tier auto|<subfolder>):")
        for t in entry.get("tiers") or []:
            mark = "*" if (rec_tier and t["subfolder"] == rec_tier["subfolder"]) else " "
            say("info", "  %s %-26s %2s GB  %s" % (mark, t["subfolder"], t.get("download_gib", "?"), t.get("label", "")))
        say("info", "Optional add-ons (--with id1,id2 | all | none):")
        for a in entry.get("addons") or []:
            say("info", "    %-10s -> %-22s (%s GB) %s" % (a["id"], a["subfolder"], a.get("download_gib", "?"), a.get("label", "")))
        eng = load_settings().get("engram_tables_dir")
        say("info", "Shared Engram tables dir: %s" % (eng if eng else "not set (run: scripts/bline-ctl.sh models set-engram-dir <DIR>)"))
    print()
    say("ok" if status == "fits" else "stop" if status == "does-not-fit" else "warn", "fit on this box: %s" % BADGES.get(status, status))
    for reason in fit.get("reasons") or []:
        say("info", "  - %s" % reason)
    if rec_reason:
        say("info", "  - %s" % rec_reason)
    for note in fit.get("notes") or []:
        say("info", "  ! %s" % note)
    if fit.get("recommended_tp") and fit.get("max_copies"):
        say("info", "  tensor parallel %s, up to %s cop%s" % (fit["recommended_tp"], fit["max_copies"],
                                                             "y" if fit["max_copies"] == 1 else "ies"))
    on_disk = "%s%s" % (state.get("path") or entry.get("local_dir_name"), " (active)" if state.get("active") else "")
    say("info", "  on disk: %s" % (on_disk if state.get("installed") else "not installed on this box"))
    print()
    if is_unified:
        say("plan", "install: scripts/bline-ctl.sh models install %s --tier %s --with drafter --dry-run" % (
            entry.get("id"), rec_tier["subfolder"] if rec_tier else "auto"))
        if rec_tier and rec_tp:
            plan = plan_unified_hf(entry, rec_tier, rec_tp, [], args.models_dir, load_settings().get("engram_tables_dir"))
            say("info", "  fetch: %s" % plan["hf_cmd"])
            say("info", "  serve: %s" % plan["launch_cmd"])
        return 0
    say("plan", "install: %s" % (entry.get("install_cmd") or "scripts/bline-ctl.sh models install %s" % entry.get("id")))
    # the flags `info` has not (it runs nothing) are not part of the command it shows
    argv, _script = plan_for(entry, argparse.Namespace(yes=False, dry_run=False, no_serve=False,
                                                      models_dir=args.models_dir, model_dir=[]))
    say("info", "  runs: %s" % " ".join(shlex.quote(a) for a in argv))
    if group_of(entry) in ("upstream_download", "ds41_iq"):
        say("info", "  then: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    return 0


def shell_of(script):
    """How a .sh script of this repo is run: itself when it is executable, else through bash."""
    if not os.path.isfile(script):
        die("no %s in this repository" % script)
    return [script] if os.access(script, os.X_OK) else ["bash", script]


def forwarded(args):
    """The flags this command passes on to the installer: only the ones that were given."""
    out = []
    if args.yes:
        out.append("--yes")
    if args.dry_run:
        out.append("--dry-run")
    if args.no_serve:
        out.append("--no-serve")
    if args.models_dir:
        out += ["--models-dir", args.models_dir]
    for folder in args.model_dir or []:
        out += ["--model-dir", folder]
    if getattr(args, "downloader", None):
        out += ["--downloader", args.downloader]
    for folder in getattr(args, "import_dir", None) or []:
        out += ["--import-dir", folder]
    if getattr(args, "mirror", None):
        if not MIRROR_RE.match(args.mirror):
            die("--mirror takes a plain mirror name (letters, digits, - and _)", 2)
        out += ["--mirror", args.mirror]
    return out


def plan_for(entry, args):
    """The command line `install` would run for this entry, and the script it is. Everything in it comes from the
    catalog and is checked here, so a bad catalog entry stops before anything is executed."""
    if group_of(entry) in ("bline_install_sh", "ds41_iq"):
        argv = shell_of(INSTALL_DS41_SH if group_of(entry) == "ds41_iq" else INSTALL_SH)
        for piece in entry.get("install_args") or []:
            if not isinstance(piece, str) or not piece or any(c in piece for c in "\x00\n"):
                die("the catalog's install_args for %s are not plain arguments" % entry.get("id"))
            argv.append(piece)
        return argv + forwarded(args), (INSTALL_DS41_SH if group_of(entry) == "ds41_iq" else INSTALL_SH)
    repo = entry.get("repo")
    folder = entry.get("local_dir_name") or (repo or "").rsplit("/", 1)[-1]
    if not isinstance(repo, str) or not REPO_RE.match(repo):
        die("the catalog's repo for %s is not a Hugging Face repository id" % entry.get("id"))
    if not isinstance(folder, str) or not NAME_RE.match(folder):
        die("the catalog's model folder for %s is not a single folder name" % entry.get("id"))
    return shell_of(DOWNLOAD_SH) + [repo, folder], DOWNLOAD_SH


def confirm(entry):
    """An upstream checkpoint is somebody else's licence and gigabytes: say what it is, then ask."""
    print("licence: %s" % (entry.get("license_note") or "see the repository's own licence"))
    if not sys.stdin.isatty():
        die("no terminal to ask on: run again with --yes to accept the licence and start the download", 2)
    try:
        answer = input("download %s now? [y/N] " % entry.get("id"))
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        say("stop", "not confirmed: nothing was downloaded")
        raise SystemExit(2)


def choose_unified_interactive(entry, hw, default_tier, default_tp, settings):
    """Interactive Choose-Your-Own-Adventure prompt for unified HF hubs on a real TTY."""
    tiers = entry.get("tiers") or []
    addons_cat = entry.get("addons") or []
    print("\nChoose Your Own Adventure — %s (%s)" % (entry.get("name"), card_summary(hw)))
    for idx, t in enumerate(tiers, 1):
        mark = " [recommended]" if (default_tier and t["subfolder"] == default_tier["subfolder"]) else ""
        print("  %d) %-26s (%s GB) %s%s" % (idx, t["subfolder"], t.get("download_gib", "?"), t.get("label", ""), mark))
    try:
        raw_t = input("Select GPU tier [Enter = %s]: " % default_tier["subfolder"]).strip()
    except EOFError:
        raw_t = ""
    tier, tp = default_tier, default_tp
    if raw_t:
        if raw_t.isdigit() and 1 <= int(raw_t) <= len(tiers):
            req_name = tiers[int(raw_t) - 1]["subfolder"]
        else:
            req_name = raw_t
        tier, tp, reason = select_unified_tier(entry, hw, req_name)
        if not tier or not tp:
            say("stop", reason or "selected tier does not fit this box")
            raise SystemExit(1)

    selected_addons = []
    if addons_cat:
        print("\nOptional add-ons (comma-separated ids/numbers, 'all', or Enter for none):")
        for idx, a in enumerate(addons_cat, 1):
            print("  %d) %-10s (%s GB) %s" % (idx, a["id"], a.get("download_gib", "?"), a.get("label", "")))
        try:
            raw_a = input("Add-ons [none]: ").strip()
        except EOFError:
            raw_a = ""
        if raw_a:
            mapped = []
            for p in raw_a.split(","):
                p = p.strip()
                if p.isdigit() and 1 <= int(p) <= len(addons_cat):
                    mapped.append(addons_cat[int(p) - 1]["id"])
                elif p:
                    mapped.append(p)
            selected_addons = resolve_unified_addons(entry, mapped)

    engram_dir = settings.get("engram_tables_dir")
    if any(a.get("needs_engram_tables") for a in selected_addons) and not engram_dir:
        try:
            raw_e = input("Shared DeepSeek Engram tables folder (saved once for all models; Enter to skip): ").strip()
        except EOFError:
            raw_e = ""
        if raw_e:
            engram_dir = _validate_path_str(raw_e, "engram_tables_dir")
            settings["engram_tables_dir"] = engram_dir
            save_settings(settings)
            say("ok", "saved shared engram_tables_dir=%s to %s" % (engram_dir, settings_path()))
    return tier, tp, selected_addons, engram_dir


def cmd_install_unified(args, entry, hw, state, fit):
    """Handle `models install <unified-id>` with GPU tier auto-selection, `--with` add-ons, and shared Engram dir."""
    status = str(fit.get("status"))
    json_out = bool(args.dry_run and getattr(args, "json", False))
    if not json_out:
        for line in list(fit.get("reasons") or []) + list(fit.get("notes") or []):
            say("info", line)
    if status == "does-not-fit":
        say("stop", "%s does not fit this box: nothing was downloaded." % entry.get("id"))
        return 1

    tier_req = args.tier or "auto"
    tier, tp, tier_reason = select_unified_tier(entry, hw, tier_req)
    if not tier or not tp:
        say("stop", "%s: nothing was downloaded." % (tier_reason or "no tier fits this box"))
        return 1

    settings = load_settings()
    engram_dir = settings.get("engram_tables_dir")
    save_engram_after = False
    if args.engram_tables:
        engram_dir = _validate_path_str(args.engram_tables, "--engram-tables")
        save_engram_after = True

    addons = resolve_unified_addons(entry, args.with_addons)
    interactive = (not args.yes and not args.dry_run and sys.stdin.isatty()
                   and args.tier is None and not args.with_addons)
    if interactive:
        tier, tp, addons, engram_dir = choose_unified_interactive(entry, hw, tier, tp, settings)

    plan = plan_unified_hf(entry, tier, tp, addons, args.models_dir, engram_dir=engram_dir)

    disk_free = hw.get("disk_free_gib")
    disk_warn = None
    if not state.get("installed") and disk_free is not None and float(disk_free) < plan["disk_need_gib"]:
        disk_warn = "selected plan needs ~%.1f GiB disk, %s GiB free" % (plan["disk_need_gib"], disk_free)
        if not json_out:
            say("warn", disk_warn)

    if args.dry_run:
        if json_out:
            out = dict(plan)
            out["fit"] = fit
            if disk_warn:
                out["disk_warning"] = disk_warn
            print(json.dumps(out, indent=2))
            return 0
        say("info", "licence: %s" % (entry.get("license_note") or "see the repository's own licence"))
        say("info", "tier: %s (%s, tp %d, ~%.1f GB download)" % (plan["tier"], plan["tier_label"], plan["tp"], plan["download_gib"]))
        say("info", "add-ons: %s" % (", ".join(plan["addons"]) if plan["addons"] else "none"))
        if save_engram_after:
            say("info", "would save shared engram_tables_dir=%s to %s" % (engram_dir, settings_path()))
        if plan["engram_placeholder"]:
            say("warn", "shared Engram tables folder not configured yet; set it once with: scripts/bline-ctl.sh models set-engram-dir <DIR>")
        say("plan", "would run: %s" % plan["hf_cmd"])
        say("plan", "into the folder: %s" % plan["target_dir"])
        say("plan", "then serve with: %s" % plan["launch_cmd"])
        say("ok", "dry run: nothing was downloaded")
        return 0

    if not args.yes and not sys.stdin.isatty():
        die("no terminal to ask on: run again with --yes (or --dry-run) to download %s" % entry.get("id"), 2)
    if not args.yes:
        confirm(entry)

    if save_engram_after:
        settings["engram_tables_dir"] = engram_dir
        save_settings(settings)
        say("ok", "saved shared engram_tables_dir=%s to %s" % (engram_dir, settings_path()))

    hf_bin = shutil.which("hf")
    if not hf_bin:
        die("`hf` CLI not found on PATH; install huggingface_hub or re-run with --dry-run to copy the exact command", 1)
    argv = [hf_bin] + plan["hf_argv"][1:]
    say("plan", "running: %s" % plan["hf_cmd"])
    try:
        code = subprocess.call(argv, cwd=REPO)
    except OSError as e:
        die("cannot run hf: %s" % (e.strerror or e), 1)
    if code:
        say("stop", "hf download exited %d" % code)
        return code if code > 1 else 1
    say("ok", "downloaded %s (%s) into %s" % (entry.get("id"), plan["tier"], plan["target_dir"]))
    if plan["engram_placeholder"]:
        say("warn", "set your shared Engram tables folder once with: scripts/bline-ctl.sh models set-engram-dir <DIR>")
    say("plan", "serve with: %s" % plan["launch_cmd"])
    return 0


def cmd_install(args, lib, catalog, entries):
    entry = find(entries, args.id)
    hw = hardware(lib, args.models_dir)
    state = state_of(entry, installed_map(lib, args.models_dir))
    fit = fit_of(lib, entry, hw, state)             # the fit gate: it runs before anything is downloaded
    if group_of(entry) == "unified_hf":
        return cmd_install_unified(args, entry, hw, state, fit)
    status = str(fit.get("status"))
    for line in list(fit.get("reasons") or []) + list(fit.get("notes") or []):
        say("info", line)
    if status == "does-not-fit":
        say("stop", "%s does not fit this box: nothing was downloaded." % entry.get("id"))
        return 1
    upstream = group_of(entry) == "upstream_download"
    if upstream and (args.downloader or args.import_dir or args.mirror):
        say("warn", "--downloader, --import-dir and --mirror apply to B-Line pre-baked models only; this checkpoint is fetched by scripts/download-model.sh, so they are ignored")
    if status == "needs-disk":
        say("warn", "not enough free disk here: the script below checks the disk again before it writes anything")
    argv, script = plan_for(entry, args)
    shown = " ".join(shlex.quote(a) for a in argv)
    if upstream and args.dry_run:
        # scripts/download-model.sh has no --dry-run of its own: the plan is printed and nothing is fetched
        say("info", "licence: %s" % (entry.get("license_note") or "see the repository's own licence"))
        say("plan", "would run: %s" % shown)
        say("plan", "into the folder: %s" % os.path.join(
            os.environ.get("MODELS_DIR") or os.path.expanduser("~/models"), entry.get("local_dir_name") or ""))
        say("plan", "then start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
        say("ok", "dry run: nothing was downloaded")
        return 0
    if not args.yes and not args.dry_run and not sys.stdin.isatty():
        # a real run needs a yes. install.sh stops at its own question without a terminal, so say it here first;
        # --dry-run asks nothing (install.sh only prints "(would ask)" under it) and always goes through.
        die("no terminal to ask on: run again with --yes to %s"
            % ("download the checkpoint" if upstream else "download and build the model"), 2)
    if upstream and not args.yes:
        confirm(entry)      # the licence of somebody else's checkpoint, before gigabytes are fetched
    # a B-Line variant runs even under --dry-run: install.sh takes that flag itself and changes nothing with it
    say("plan", "running: %s" % shown)
    try:
        code = subprocess.call(argv, cwd=REPO)
    except OSError as e:
        die("cannot run %s: %s" % (script, e.strerror or e), 1)
    if code:
        say("stop", "%s exited %d" % (script, code))
        return code if code > 1 else 1
    if upstream:
        say("ok", "downloaded into %s" % os.path.join(os.environ.get("MODELS_DIR") or os.path.expanduser("~/models"),
                                                      entry.get("local_dir_name") or ""))
        say("plan", "start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    else:
        say("ok", "%s finished%s" % (os.path.basename(script), " (dry run: it changed nothing)" if args.dry_run else ""))
        if group_of(entry) == "ds41_iq" and not args.dry_run:
            say("plan", "start it with: XEN_MODEL_ENV=%s %s" % (entry.get("preset"), START_SERVER))
    return 0


def cmd_set_engram_dir(args):
    norm = _validate_path_str(args.dir, "engram_tables_dir")
    data = load_settings()
    data["engram_tables_dir"] = norm
    saved = save_settings(data)
    say("ok", "saved shared engram_tables_dir=%s in %s" % (norm, saved))
    if os.path.isdir(norm):
        has_manifest = any(os.path.isfile(os.path.join(norm, f)) for f in ("engram-L1.json", "engram.json"))
        if has_manifest:
            say("info", "found Engram manifest inside %s" % norm)
        else:
            say("info", "directory exists (manifest will be checked when serving with --engram-graft)")
    else:
        say("warn", "directory %s does not exist yet (pre-configured for when tables are downloaded)" % norm)
    return 0


def cmd_get_engram_dir(args):
    data = load_settings()
    val = data.get("engram_tables_dir")
    if getattr(args, "json", False):
        print(json.dumps({"settings_file": settings_path(), "engram_tables_dir": val,
                          "exists": bool(val and os.path.isdir(val))}, indent=2))
        return 0
    if val:
        print(val)
    else:
        say("info", "engram_tables_dir is not set (configure once with: scripts/bline-ctl.sh models set-engram-dir <DIR>)")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv) or ["list"]
    ap = argparse.ArgumentParser(prog="bline-models.py", description="What B-Line can run on this box, and how to install it.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="every model, grouped, with its fit on this box")
    p.add_argument("--all", action="store_true", help="also show the models that do not fit this box")
    p.add_argument("--json", action="store_true", help="JSON instead of a table")
    p.add_argument("--models-dir", help="the models folder to look in (default $MODELS_DIR, else ~/models)")
    p = sub.add_parser("info", help="one model in full: sizes, speeds, licence, fit, install command")
    p.add_argument("id", help="the model id (`models list` shows them)")
    p.add_argument("--tier", default="auto", help="unified hubs: inspect a specific GPU tier subfolder or auto")
    p.add_argument("--json", action="store_true", help="JSON instead of text")
    p.add_argument("--models-dir", help="the models folder to look in (default $MODELS_DIR, else ~/models)")
    p = sub.add_parser("install", help="install one model (refuses one that does not fit this box)")
    p.add_argument("id", help="the model id (`models list` shows them)")
    p.add_argument("--tier", default=None, help="unified hubs: GPU tier subfolder (default: auto-selected for detected cards)")
    p.add_argument("--with", dest="with_addons", action="append", default=[], help="unified hubs: comma-separated optional add-ons (e.g. drafter,vision,kvqsa,selfspec,engram, all, none)")
    p.add_argument("--engram-tables", help="unified hubs: shared DeepSeek Engram tables directory (also saved to ~/.bline/settings)")
    p.add_argument("--yes", action="store_true", help="answer yes to the licence question and to the installer's own")
    p.add_argument("--dry-run", action="store_true", help="print what would run, change nothing")
    p.add_argument("--json", action="store_true", help="with --dry-run on unified hubs: output structured JSON plan")
    p.add_argument("--models-dir", help="where the download and the built model go (passed on)")
    p.add_argument("--model-dir", action="append", default=[], help="a folder of model files already on disk (repeat; passed on)")
    p.add_argument("--no-serve", action="store_true", help="build but start nothing (passed on)")
    p.add_argument("--downloader", choices=("hf", "native"), help="B-Line installer models: native (default; scripts/bline-fetch.py: no pipx/hf needed, progress with ETA, resume, mirror fallback, checksum per file) or hf")
    p.add_argument("--import-dir", action="append", default=[], help="B-Line pre-baked models: a folder to search for model files you already have (repeat); only what is missing is downloaded")
    p.add_argument("--mirror", help="native downloader: use only this mirror (scripts/data/mirrors.json)")
    p = sub.add_parser("set-engram-dir", help="save your shared DeepSeek Engram tables folder once in ~/.bline/settings")
    p.add_argument("dir", help="directory holding the shared DeepSeek Layer-1 Engram tables")
    p = sub.add_parser("get-engram-dir", help="print the configured shared Engram tables folder from ~/.bline/settings")
    p.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)
    if args.command == "set-engram-dir":
        return cmd_set_engram_dir(args)
    if args.command == "get-engram-dir":
        return cmd_get_engram_dir(args)
    catalog, entries = load_catalog()
    lib = load_lib()
    return {"list": cmd_list, "info": cmd_info, "install": cmd_install}[args.command](args, lib, catalog, entries)


if __name__ == "__main__":
    raise SystemExit(main())
