#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Offline unit & CLI contract tests for the Hy4.1-flash Wave 1 + Wave 2 unified HF catalog entry and docs.

Standard library only, no network, no GPU.
"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CLI = os.path.join(REPO, "scripts", "bline-models.py")
CATALOG_PATH = os.path.join(REPO, "scripts", "data", "models-catalog.json")
FAKE_MACHINE = os.path.join(HERE, "make-fake-machine.sh")
DOC_PATH = os.path.join(REPO, "docs", "hy41-flash.md")

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", name, ("- " + detail) if detail else "", file=sys.stderr)


def make_machine(work, tag, count, pci_rewrite=None):
    d = os.path.join(work, "machine-" + tag)
    r = subprocess.run(["bash", FAKE_MACHINE, d, str(count), "256"], capture_output=True, text=True)
    assert r.returncode == 0, "make-fake-machine failed: %s" % r.stderr
    sysdir = os.path.join(d, "sys")
    meminfo = os.path.join(d, "meminfo")
    if pci_rewrite:
        pci_root = os.path.join(sysdir, "bus", "pci", "devices")
        for addr in sorted(os.listdir(pci_root)):
            f = os.path.join(pci_root, addr, "device")
            if os.path.isfile(f) and open(f, encoding="ascii").read().strip() == "0xe223":
                open(f, "w", encoding="ascii").write("0x%s\n" % pci_rewrite)
    return sysdir, meminfo


def run_cli(args, machine, extra_env=None):
    sysdir, meminfo = machine
    env = os.environ.copy()
    env["BLINE_SYSFS"] = sysdir
    env["BLINE_MEMINFO"] = meminfo
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-I", CLI] + args, env=env, capture_output=True, text=True, cwd=REPO)


def main():
    work = tempfile.mkdtemp(prefix="bline-hy41-test-")
    try:
        # 1. Catalog invariants (hy41-flash + 3 legacy install.sh entries preserved)
        cat = json.load(open(CATALOG_PATH, encoding="utf-8"))
        by_id = {m["id"]: m for m in cat["models"]}
        for legacy in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "deepseek41-flash-1214-iq"):
            check("legacy catalog entry %s preserved" % legacy, legacy in by_id)
        entry = by_id.get("hy41-flash", {})
        check("hy41-flash exists in catalog", isinstance(entry, dict) and bool(entry))
        check("hy41-flash install_mode is unified_hf", entry.get("install_mode") == "unified_hf")
        check("hy41-flash repo is nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
              entry.get("repo") == "nxtlvltech/Tencent-Hy4.1-Flash-B-Line")
        check("hy41-flash arch is hy41", entry.get("arch") == "hy41")
        check("hy41-flash supports 1,2,3,4 cards", entry.get("cards_supported") == [1, 2, 3, 4])

        tier_subs = [t["subfolder"] for t in entry.get("tiers", [])]
        for req_sub in ("INT4-Main", "3xB70-96GB-IQ3S-Flagship", "2xB70-64GB-IQ2S-Mix", "2xB60-48GB-IQ2XXS-Mix"):
            check("hy41-flash tier includes " + req_sub, req_sub in tier_subs, str(tier_subs))
        addon_ids = [a["id"] for a in entry.get("addons", [])]
        check("hy41-flash addons include engram, drafter, vision",
              addon_ids == ["engram", "drafter", "vision"], str(addon_ids))
        eng_addon = next((a for a in entry.get("addons") or [] if a["id"] == "engram"), {})
        check("hy41-flash engram addon uses --engram-tables and does NOT hijack shared DeepSeek engram_tables_dir",
              eng_addon.get("subfolder") == "Engram-FP8"
              and eng_addon.get("server_flag") == "--engram-tables"
              and eng_addon.get("needs_engram_tables") is False)
        check("hy41-flash catalog entry has zero dollar GPU prices",
              re.search(r"\$[0-9]", json.dumps(entry)) is None)

        # 2. Fake machines: 4b70, 3b70, 4b60, 2b70, 2b60, 1b70, 1b60, 1b580
        machines = {
            "4b70": make_machine(work, "4b70", 4),
            "3b70": make_machine(work, "3b70", 3),
            "4b60": make_machine(work, "4b60", 4, pci_rewrite="e211"),
            "2b70": make_machine(work, "2b70", 2),
            "2b60": make_machine(work, "2b60", 2, pci_rewrite="e211"),
            "1b70": make_machine(work, "1b70", 1),
            "1b60": make_machine(work, "1b60", 1, pci_rewrite="e211"),
            "1b580": make_machine(work, "1b580", 1, pci_rewrite="e20b"),
        }

        settings_file = os.path.join(work, "settings.env")
        models_dir = os.path.join(work, "models")
        base_env = {"BLINE_SETTINGS_FILE": settings_file, "MODELS_DIR": models_dir}

        # 3. Auto-select matrix across all 6 viable Intel Arc Pro configurations
        auto_cases = [
            ("4x B70", "4b70", "INT4-Main", 4),
            ("3x B70", "3b70", "3xB70-96GB-IQ3S-Flagship", 3),
            ("4x B60", "4b60", "3xB70-96GB-IQ3S-Flagship", 4),
            ("2x B70", "2b70", "2xB70-64GB-IQ2S-Mix", 2),
            ("2x B60", "2b60", "2xB60-48GB-IQ2XXS-Mix", 2),
            ("1x B70", "1b70", "INT4-Main", 1),
        ]
        for label, key, want_tier, want_tp in auto_cases:
            r = run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision",
                         "--dry-run", "--json"], machines[key], base_env)
            check(f"{label} dry-run json rc=0", r.returncode == 0, r.stderr)
            if r.returncode == 0:
                p = json.loads(r.stdout)
                check(f"{label} auto tier={want_tier} tp={want_tp}",
                      p["tier"] == want_tier and p["tp"] == want_tp,
                      f"got tier={p.get('tier')} tp={p.get('tp')}")
                check(f"{label} includes tier + 3 addons",
                      p["includes"] == [f"{want_tier}/*", "Engram-FP8/*", "DFly2.1/*", "Vision-SigLIP2-Q8/*"],
                      str(p["includes"]))
                check(f"{label} launch_cmd has --tp {want_tp} and all 3 addon flags",
                      f"--tp {want_tp}" in p["launch_cmd"]
                      and "--engram-tables" in p["launch_cmd"]
                      and "--drafter-model" in p["launch_cmd"]
                      and "--vision-model" in p["launch_cmd"],
                      p["launch_cmd"])

        # 4. Explicit --tier INT4-Main override works on 1x B70, 2x B70, and 3x B70 (Hybrid offload)
        for label, key, want_tp in [("1x B70", "1b70", 1), ("2x B70", "2b70", 2), ("3x B70", "3b70", 3)]:
            r = run_cli(["install", "hy41-flash", "--tier", "INT4-Main", "--with", "engram",
                         "--dry-run", "--json"], machines[key], base_env)
            check(f"{label} explicit --tier INT4-Main rc=0", r.returncode == 0, r.stderr)
            if r.returncode == 0:
                p = json.loads(r.stdout)
                check(f"{label} explicit INT4-Main selects tp={want_tp}",
                      p["tier"] == "INT4-Main" and p["tp"] == want_tp,
                      f"got tier={p.get('tier')} tp={p.get('tp')}")

        # 5. 1x B60 (24 GB) and 1x B580 (12 GB) must cleanly reject hy41-flash
        for label, key in [("1x B60", "1b60"), ("1x B580", "1b580")]:
            r = run_cli(["install", "hy41-flash", "--tier", "auto", "--dry-run"], machines[key], base_env)
            check(f"{label} rejects hy41-flash cleanly", r.returncode != 0,
                  f"rc={r.returncode} out={r.stdout}")

        # 6. Stub `hf` executable verification for 3x B70 pure-VRAM IQ3S + all 3 addons
        bin_dir = os.path.join(work, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        hf_log = os.path.join(work, "hf_calls.jsonl")
        hf_stub = os.path.join(bin_dir, "hf")
        with open(hf_stub, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\nimport json, os, sys\n"
                    "open(os.environ['HF_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n")
        os.chmod(hf_stub, stat.S_IRWXU)
        stub_env = dict(base_env)
        stub_env["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        stub_env["HF_LOG"] = hf_log
        r_yes = run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision",
                         "--yes"], machines["3b70"], stub_env)
        logged = [json.loads(line) for line in open(hf_log, encoding="utf-8")] if os.path.exists(hf_log) else []
        want_argv = [
            "download", "nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
            "--include", "3xB70-96GB-IQ3S-Flagship/*",
            "--include", "Engram-FP8/*",
            "--include", "DFly2.1/*",
            "--include", "Vision-SigLIP2-Q8/*",
            "--local-dir", os.path.join(models_dir, "hy41-flash"),
        ]
        check("3x B70 install --yes executes exact Wave 2 IQ3S hf download argv and prints --tp 3",
              r_yes.returncode == 0 and logged == [want_argv] and "--tp 3" in r_yes.stdout,
              f"rc={r_yes.returncode} logged={logged}")

        # 7. Docs verification
        check("docs/hy41-flash.md exists", os.path.isfile(DOC_PATH))
        doc = open(DOC_PATH, encoding="utf-8").read()
        for needle in (
            "Tencent Hy License, Version 1.0",
            "INT4-Main",
            "3xB70-96GB-IQ3S-Flagship",
            "2xB70-64GB-IQ2S-Mix",
            "2xB60-48GB-IQ2XXS-Mix",
            "Engram-FP8",
            "DFly2.1",
            "Vision-SigLIP2-Q8",
            "HY41ENG1",
            "XEN_HY41_ENGRAM_BACKEND=pread",
        ):
            check("docs/hy41-flash.md documents " + needle, needle in doc)
        check("docs/hy41-flash.md has zero dollar GPU prices", re.search(r"\$[0-9]", doc) is None)

        print("test-hy41-install: %d checks, %d failed" % (PASS + FAIL, FAIL))
        return 1 if FAIL else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
