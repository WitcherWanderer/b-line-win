#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
"""Offline unit & CLI contract tests for the Hy4.1-flash unified HF catalog entry and docs.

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
FAKE_MACHINE = os.path.join(HERE, "make-fake-machine.sh")
CATALOG_PATH = os.path.join(REPO, "scripts", "data", "models-catalog.json")
DOC_PATH = os.path.join(REPO, "docs", "hy41-flash.md")

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL: %s%s" % (name, (" -- " + detail) if detail else ""))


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


def run_cli(args, env):
    return subprocess.run(
        [sys.executable, "-I", CLI] + args,
        env=env,
        capture_output=True,
        text=True,
        cwd=REPO,
    )


def main():
    work = tempfile.mkdtemp(prefix="bline-hy41-test-")
    try:
        # 1. Catalog invariants (hy41-flash present + all 3 legacy install.sh entries preserved)
        cat = json.load(open(CATALOG_PATH, encoding="utf-8"))
        by_id = {m["id"]: m for m in cat["models"]}
        for legacy in ("qwen4-35b-a3b-int4", "qwen4-35b-a3b-int8", "deepseek41-flash-1214-iq"):
            check("legacy catalog entry %s preserved" % legacy, legacy in by_id)
        hy = by_id.get("hy41-flash")
        check("hy41-flash exists in models-catalog.json", isinstance(hy, dict))
        check("hy41-flash install_mode is unified_hf", hy.get("install_mode") == "unified_hf")
        check("hy41-flash repo is nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
              hy.get("repo") == "nxtlvltech/Tencent-Hy4.1-Flash-B-Line")
        check("hy41-flash cards_supported is [1, 2, 3, 4]", hy.get("cards_supported") == [1, 2, 3, 4])
        check("hy41-flash addons include engram, drafter, vision",
              [a["id"] for a in hy.get("addons") or []] == ["engram", "drafter", "vision"])
        eng_addon = next((a for a in hy.get("addons") or [] if a["id"] == "engram"), {})
        check("hy41-flash engram addon uses --engram-tables and does NOT hijack shared DeepSeek engram_tables_dir",
              eng_addon.get("subfolder") == "Engram-FP8"
              and eng_addon.get("server_flag") == "--engram-tables"
              and eng_addon.get("needs_engram_tables") is False)

        # 2. Fake machines: 4b70, 3b70, 2b70, 2b60, 1b70, 1b60, 1b580
        machines = {
            "4b70": make_machine(work, "4b70", 4),
            "3b70": make_machine(work, "3b70", 3),
            "2b70": make_machine(work, "2b70", 2),
            "2b60": make_machine(work, "2b60", 2, pci_rewrite="e211"),
            "1b70": make_machine(work, "1b70", 1),
            "1b60": make_machine(work, "1b60", 1, pci_rewrite="e211"),
            "1b580": make_machine(work, "1b580", 1, pci_rewrite="e20b"),
        }

        models_dir = os.path.join(work, "models")
        bline_home = os.path.join(work, "bline-home")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(bline_home, exist_ok=True)

        # Fake `hf` binary recording exact argv
        bin_dir = os.path.join(work, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        hf_log = os.path.join(work, "hf-calls.jsonl")
        hf_stub = os.path.join(bin_dir, "hf")
        open(hf_stub, "w", encoding="utf-8").write(
            "#!/usr/bin/env python3\nimport json, sys\n"
            "open(%r, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n" % hf_log
        )
        os.chmod(hf_stub, os.stat(hf_stub).st_mode | stat.S_IXUSR)

        def env_for(tag, ram_gb=256, disk_gb=500):
            sdir, mpath = machines[tag]
            e = dict(os.environ)
            e["PATH"] = bin_dir + ":" + e.get("PATH", "")
            e["BLINE_SYSFS"] = sdir
            e["BLINE_MEMINFO"] = mpath
            e["BLINE_FAKE_RAM_GB"] = str(ram_gb)
            e["BLINE_FAKE_DISK_GB"] = str(disk_gb)
            e["MODELS_DIR"] = models_dir
            e["BLINE_HOME"] = bline_home
            e["BLINE_SETTINGS_FILE"] = os.path.join(work, "settings.json")
            return e

        # 3. `models info hy41-flash --json` across all 7 machines
        expect_info = [
            ("4b70", "fits", "INT4-Main", 4),
            ("3b70", "fits-slower", "INT4-Main", 3),
            ("2b70", "fits-slower", "INT4-Main", 2),
            ("2b60", "fits-slower", "INT4-Main", 2),
            ("1b70", "fits-slower", "INT4-Main", 1),
            ("1b60", "does-not-fit", None, None),
            ("1b580", "does-not-fit", None, None),
        ]
        for tag, want_status, want_tier, want_tp in expect_info:
            r = run_cli(["info", "hy41-flash", "--json"], env_for(tag))
            d = json.loads(r.stdout) if r.returncode == 0 else {}
            check("info hy41-flash on %s -> status=%s tier=%s tp=%s" % (tag, want_status, want_tier, want_tp),
                  r.returncode == 0
                  and d.get("fit", {}).get("status") == want_status
                  and d.get("recommended_tier") == want_tier
                  and d.get("recommended_tier_tp") == want_tp,
                  "rc=%d fit=%s rec=%s tp=%s" % (r.returncode, d.get("fit", {}).get("status"),
                                                  d.get("recommended_tier"), d.get("recommended_tier_tp")))

        # 4. Dry-run JSON install plans on 4b70, 3b70, 2b60, 1b70
        for tag, want_tp, want_mask in [
            ("4b70", 4, "ZE_AFFINITY_MASK=0,1,2,3 "),
            ("3b70", 3, "ZE_AFFINITY_MASK=0,1,2 "),
            ("2b60", 2, "ZE_AFFINITY_MASK=0,1 "),
            ("1b70", 1, ""),
        ]:
            r = run_cli(
                ["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision", "--dry-run", "--json"],
                env_for(tag),
            )
            pl = json.loads(r.stdout) if r.returncode == 0 else {}
            target = os.path.join(models_dir, "hy41-flash")
            lcmd = pl.get("launch_cmd", "")
            check("dry-run install hy41-flash on %s wires TP%d + all 4 folders" % (tag, want_tp),
                  r.returncode == 0
                  and pl.get("tp") == want_tp
                  and pl.get("tier") == "INT4-Main"
                  and pl.get("includes") == ["INT4-Main/*", "Engram-FP8/*", "DFly2.1/*", "Vision-SigLIP2-Q8/*"]
                  and pl.get("needs_engram_tables") is False
                  and pl.get("engram_placeholder") is False
                  and ("--tp %d" % want_tp) in lcmd
                  and ("--engram-tables %s" % os.path.join(target, "Engram-FP8")) in lcmd
                  and ("--drafter-model %s" % os.path.join(target, "DFly2.1")) in lcmd
                  and ("--vision-model %s" % os.path.join(target, "Vision-SigLIP2-Q8")) in lcmd
                  and (lcmd.startswith(want_mask) if want_mask else "ZE_AFFINITY_MASK=" not in lcmd),
                  "rc=%d cmd=%s" % (r.returncode, lcmd))

        # 5. --with all selects engram,drafter,vision; bad tier/addon exits 2; non-TTY without --yes exits 2
        r_all = run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "all", "--dry-run", "--json"], env_for("4b70"))
        pl_all = json.loads(r_all.stdout) if r_all.returncode == 0 else {}
        check("--with all selects engram, drafter, vision",
              r_all.returncode == 0 and pl_all.get("addons") == ["engram", "drafter", "vision"],
              str(pl_all.get("addons")))
        check("unknown --tier exits 2",
              run_cli(["install", "hy41-flash", "--tier", "BOGUS", "--dry-run"], env_for("4b70")).returncode == 2)
        check("unknown --with exits 2",
              run_cli(["install", "hy41-flash", "--with", "bogus", "--dry-run"], env_for("4b70")).returncode == 2)
        check("non-TTY without --yes exits 2",
              run_cli(["install", "hy41-flash", "--tier", "auto", "--with", "engram"], env_for("4b70")).returncode == 2
              and not os.path.exists(hf_log))
        check("1x B60 refuses install (exit 1)",
              run_cli(["install", "hy41-flash", "--tier", "auto", "--dry-run"], env_for("1b60")).returncode == 1)

        # 6. --yes executes exact hf argv on 3x B70
        r_yes = run_cli(
            ["install", "hy41-flash", "--tier", "auto", "--with", "engram,drafter,vision", "--yes"],
            env_for("3b70"),
        )
        logged = [json.loads(line) for line in open(hf_log, encoding="utf-8")] if os.path.exists(hf_log) else []
        want_argv = [
            "download", "nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
            "--include", "INT4-Main/*",
            "--include", "Engram-FP8/*",
            "--include", "DFly2.1/*",
            "--include", "Vision-SigLIP2-Q8/*",
            "--local-dir", os.path.join(models_dir, "hy41-flash"),
        ]
        check("3x B70 install --yes executes exact hf download argv and prints --tp 3",
              r_yes.returncode == 0 and logged == [want_argv] and "--tp 3" in r_yes.stdout,
              "rc=%d logged=%s" % (r_yes.returncode, logged))

        # 7. Docs verification (docs/hy41-flash.md exists, accurate license/packs, zero $ GPU prices)
        check("docs/hy41-flash.md exists", os.path.isfile(DOC_PATH))
        doc = open(DOC_PATH, encoding="utf-8").read()
        for needle in ("Tencent Hy License, Version 1.0", "INT4-Main", "Engram-FP8", "DFly2.1", "Vision-SigLIP2-Q8", "HY41ENG1", "XEN_HY41_ENGRAM_BACKEND=pread"):
            check("docs/hy41-flash.md documents %s" % needle, needle in doc)
        check("docs/hy41-flash.md has zero dollar GPU prices", re.search(r"\$[0-9]", doc) is None)

        print("test-hy41-install: %d checks, %d failed" % (PASS + FAIL, FAIL))
        return 1 if FAIL else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
