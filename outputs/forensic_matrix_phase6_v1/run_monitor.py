#!/usr/bin/env python3
"""Phase 6 out-of-process resource/progress monitor (read-only)."""
import json, os, sys, time, subprocess, shutil
from datetime import datetime, timezone

ROOT = sys.argv[1]
PID = int(sys.argv[2])
CONSOLE = sys.argv[3]
INTERVAL = 15
LOG_EVERY = 30

def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = float(v.split()[0]) / 1024.0  # MB
    return d

def proc_rss(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0

def proc_cpu(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().split()
        return (int(parts[13]) + int(parts[14])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return 0.0

def loadavg():
    return os.getloadavg()

def gpu():
    try:
        out = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"], text=True, timeout=4).strip()
        return out
    except Exception:
        return "unavailable"

def read_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default

def scan():
    done, running, failed = [], [], []
    for name in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, name)
        if not os.path.isdir(d):
            continue
        m = read_json(os.path.join(d, "experiment_metadata.json"))
        if not m:
            continue
        st = m.get("status")
        if st == "completed":
            done.append(m)
        elif st == "failed":
            failed.append(m)
        elif st in ("running", "in_progress"):
            running.append(m)
    return done, running, failed

def current_info():
    done, running, failed = scan()
    cur = running[0] if running else None
    if cur is not None:
        cfg = read_json(os.path.join(ROOT, cur["experiment_id"], "config.json"), {})
        cur = dict(cur)
        cur.setdefault("model_architecture", cfg.get("model_architecture"))
        cur["representation"] = cfg.get("feature_representation")
        cur["train_fraction"] = cfg.get("train_fraction")
    if cur is None:
        # most recently created dir lacking success/failure metadata
        cands = []
        for name in os.listdir(ROOT):
            d = os.path.join(ROOT, name)
            if os.path.isdir(d) and os.path.isfile(os.path.join(d, "config.json")):
                m = read_json(os.path.join(d, "experiment_metadata.json"))
                if not m or m.get("status") not in ("completed", "failed"):
                    cands.append((os.path.getmtime(os.path.join(d, "config.json")), name))
        if cands:
            name = max(cands)[1]
            cfg = read_json(os.path.join(ROOT, name, "config.json"), {})
            cur = {"experiment_id": name, "status": "starting", "duration_sec": 0,
                   "model_architecture": cfg.get("model_architecture"),
                   "representation": cfg.get("feature_representation")}
    epoch = None; hist = None
    if cur:
        h = read_json(os.path.join(ROOT, cur["experiment_id"], "history.json"))
        if not h:
            h = read_json(os.path.join(ROOT, cur["experiment_id"], "training_history.json"))
        if isinstance(h, list) and h:
            hist = h[-1]
            epoch = hist.get("epoch")
    return done, running, failed, cur, epoch, hist

start = time.time()
last_log = 0.0
log_path = os.path.join(ROOT, "system_monitor.log")
prev_cpu_t, prev_cpu_v = None, None
peak_rss = 0.0
min_avail = 1e9
min_disk = 1e9
last_completed_count = 0

while True:
    now = time.time()
    mi = meminfo()
    avail_gb = mi.get("MemAvailable", 0.0) / 1024.0
    total_gb = mi.get("MemTotal", 0.0) / 1024.0
    rss_gb = proc_rss(PID) / 1024.0
    cpu_t = proc_cpu(PID)
    cpu_pct = 0.0
    if prev_cpu_t is not None and now > prev_cpu_t:
        cpu_pct = 100.0 * (cpu_t - prev_cpu_v) / (now - prev_cpu_t)
    prev_cpu_t, prev_cpu_v = now, cpu_t
    du = shutil.disk_usage(ROOT)
    disk_gb = du.free / (1024.0**3)
    l1, l5, l15 = loadavg()
    done, running, failed, cur, epoch, hist = current_info()
    peak_rss = max(peak_rss, rss_gb)
    min_avail = min(min_avail, avail_gb)
    min_disk = min(min_disk, disk_gb)
    warnings = []
    if avail_gb < 4.0: warnings.append("CRITICAL: available RAM < 4 GB")
    elif avail_gb < 5.0: warnings.append("WARN: available RAM < 5 GB")
    if rss_gb > 8.0: warnings.append("CRITICAL: process RSS > 8 GB")
    elif rss_gb > 7.0: warnings.append("WARN: process RSS > 7 GB")
    if disk_gb < 2.0: warnings.append("CRITICAL: free disk < 2 GB")
    elif disk_gb < 3.0: warnings.append("WARN: free disk < 3 GB")
    if failed: warnings.append("FAILED: " + ",".join(m.get("experiment_id","?") for m in failed))
    line = (f"{datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")} "
            f"avail_RAM={avail_gb:.2f}GB rss={rss_gb:.2f}GB cpu={cpu_pct:.1f}% "
            f"load={l1:.2f}/{l5:.2f}/{l15:.2f} disk_free={disk_gb:.2f}GB "
            f"gpu=[{gpu()}] completed={len(done)}/75 running={cur.get("experiment_id") if cur else None} "
            f"epoch={epoch} " + (" | ".join(warnings) if warnings else "OK"))
    if now - last_log >= LOG_EVERY:
        os.makedirs(ROOT, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")
        last_log = now
    durations = [m.get("duration_sec") for m in done if isinstance(m.get("duration_sec"), (int,float))]
    mean_dur = (sum(durations[-20:]) / len(durations[-20:])) if durations else 0.0
    remaining = 75 - len(done)
    progress = {
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "completed": len(done),
        "total": 75,
        "failed": len(failed),
        "interrupted": 0,
        "current_experiment": cur.get("experiment_id") if cur else None,
        "current_model": (cur or {}).get("model_architecture"),
        "current_representation": (cur or {}).get("representation"),
        "current_train_fraction": (cur or {}).get("train_fraction"),
        "current_epoch": epoch,
        "current_duration_sec": round(now - start, 1),
        "last_completed": (max(done, key=lambda m: m.get("completed_at","")) if done else None),
        "available_ram_gb": round(avail_gb, 2),
        "process_rss_gb": round(rss_gb, 3),
        "cpu_percent": round(cpu_pct, 1),
        "load": [round(l1,2), round(l5,2), round(l15,2)],
        "free_disk_gb": round(disk_gb, 2),
        "gpu": gpu(),
        "peak_process_rss_gb": round(peak_rss, 3),
        "min_available_ram_gb": round(min_avail, 2),
        "min_free_disk_gb": round(min_disk, 2),
        "mean_completed_duration_sec": round(mean_dur, 2),
        "eta_seconds": round(mean_dur * remaining, 1),
        "warnings": warnings,
    }
    tmp = os.path.join(ROOT, "training_progress.json.tmp")
    with open(tmp, "w") as f:
        json.dump(progress, f, indent=2)
    os.replace(tmp, os.path.join(ROOT, "training_progress.json"))
    with open(os.path.join(ROOT, "training_progress.log"), "a") as f:
        f.write(f"{progress["updated_at"]} | {len(done)}/75 | cur={progress["current_experiment"]} | "
                f"epoch={epoch} | avail={avail_gb:.2f}GB rss={rss_gb:.2f}GB disk={disk_gb:.2f}GB | "
                f"eta={progress["eta_seconds"]:.0f}s" + (" | " + "; ".join(warnings) if warnings else "") + "\n")
    if not os.path.exists(f"/proc/{PID}") or os.path.exists(os.path.join(ROOT, "MONITOR_STOP")):
        with open(log_path, "a") as f:
            f.write(f"{datetime.now().isoformat(timespec="seconds")} MONITOR STOP (runner exited)\n")
        break
    time.sleep(INTERVAL)