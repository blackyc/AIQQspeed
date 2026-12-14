"""IL 增量训练支撑：数据质量筛选、回放分层、版本注册/门禁/回滚、全量触发。"""
from __future__ import annotations
import hashlib, json, math, shutil, time, zlib
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / "data" / "demos"
CACHE = ROOT / "data" / "cache"
MANIFESTS = ROOT / "data" / "manifests"
MODELS = ROOT / "data" / "models"
VERSIONS = MODELS / "versions"
REGISTRY = MODELS / "registry.json"
BEST_MODEL = MODELS / "il_best.pt"
ACTIONS = ("accel", "brake", "left", "right", "drift", "item", "nitro")

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

def _read_json(path: Path) -> dict:
    if not path.exists(): return {}
    try: return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception: return {}

def load_demo_rows(name: str):
    p = DEMOS / name / "demo.jsonl"
    if not p.exists(): return [], []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    race = [r for r in rows if r.get("rs", 0) > 0.8] or rows
    return rows, race

def _demo_sha(name: str) -> str:
    p = DEMOS / name / "demo.jsonl"
    if not p.exists(): return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def _speed_rows(name: str, race: list[dict]):
    p = DEMOS / name / "demo_spd.jsonl"
    if not p.exists(): return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_f = {r.get("f"): r for r in rows if r.get("f")}
    by_t = {round(float(r["t"]), 3): r for r in rows if "t" in r}
    out = []
    for r in race:
        sr = by_f.get(r.get("f"))
        if sr is None and "t" in r: sr = by_t.get(round(float(r["t"]), 3))
        out.append(None if (sr is None or sr.get("spd") is None) else float(sr["spd"]))
    return out

def analyze_run(name: str, min_speed: float = 15.0, crash_drop: float = 60.0,
                crash_window_s: float = 0.5, crash_pad_s: float = 0.4,
                min_good_ratio: float = 0.25) -> dict:
    _rows, race = load_demo_rows(name)
    n = len(race)
    meta = _read_json(DEMOS / name / "meta.json")
    reasons = [set() for _ in range(n)]
    run_reject = []
    for key in ("finished", "completed"):
        if key in meta and meta[key] is False: run_reject.append(f"meta.{key}=false")
    for key in ("collision_count", "collisions", "crashes"):
        v = meta.get(key)
        if isinstance(v, (int, float)) and v > 0: run_reject.append(f"meta.{key}={v}")
        elif isinstance(v, (list, dict)) and len(v) > 0: run_reject.append(f"meta.{key}=nonempty")
    if str(meta.get("quality", "")).lower() in ("rejected", "bad", "failed"): run_reject.append("meta.quality=rejected")
    if str(meta.get("status", "")).lower() in ("failed", "crashed", "dns"): run_reject.append("meta.status=failed")
    t = np.array([float(r.get("t", i)) for i, r in enumerate(race)], float)
    spd = _speed_rows(name, race)
    for i, r in enumerate(race):
        if int(bool(r.get("left", 0))) and int(bool(r.get("right", 0))): reasons[i].add("both_steer")
        if any(bool(r.get(k)) for k in ("bad", "collision", "mistake", "invalid")): reasons[i].add("flagged_bad")
        low_or_unknown = spd is None or spd[i] is None
        if low_or_unknown and not any(bool(r.get(k, 0)) for k in ACTIONS): reasons[i].add("no_action")
        if spd is not None and spd[i] is not None and spd[i] <= min_speed: reasons[i].add("low_speed")
    collision_events = []
    if spd is not None and n:
        prev = None
        for i in range(n):
            if spd[i] is None: continue
            if prev is not None:
                dt = float(t[i] - t[prev]); drop = float(spd[prev] - spd[i])
                if 0 < dt <= crash_window_s and drop >= crash_drop:
                    collision_events.append({"t0": round(float(t[prev]),3), "t1": round(float(t[i]),3), "drop": round(drop,1), "spd0": spd[prev], "spd1": spd[i]})
                    for k in range(n):
                        if t[prev] - crash_pad_s <= t[k] <= t[i] + crash_pad_s: reasons[k].add("collision_proxy")
            prev = i
    counts = {}
    for rs in reasons:
        for why in rs: counts[why] = counts.get(why, 0) + 1
    explicit_fail = bool(run_reject)
    good = [] if explicit_fail else [i for i in range(n) if not reasons[i]]
    ratio = (len(good) / n) if n else 0.0
    if explicit_fail:
        tier = "rejected"; good = []; ratio = 0.0
    elif ratio < min_good_ratio: tier = "rejected"; run_reject.append(f"good_ratio={ratio:.2f}<{min_good_ratio}")
    elif ratio >= 0.75 and not collision_events: tier = "excellent"
    else: tier = "good"
    legacy = name.startswith("ref_")
    return {
        "run": name, "label_source": "replay_panel" if legacy else "bridge_recording",
        "legacy_panel": legacy, "label_trusted": not legacy,
        "total_rows": len(_rows), "race_frames": n, "good_frames": len(good),
        "good_ratio": round(ratio, 4), "tier": tier,
        "usable": tier in ("excellent", "good") and len(good) > 0,
        "good_indices": good, "excluded_reasons": counts, "run_reject_reasons": run_reject,
        "collision_events": collision_events, "speed_available": spd is not None,
        "meta": {k: meta.get(k) for k in ("run_id","hz","size","frames","race_frames","duration_s","lap_s","actions","source","note") if k in meta},
        "label_note": "ref_* 为回放面板标签（legacy）；新录制为桥事件流标签",
    }

def manifest_path(name: str) -> Path: return MANIFESTS / f"{name}.json"

def build_manifest(name: str, force: bool = False, **opts: Any) -> dict:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    p = manifest_path(name); sha = _demo_sha(name)
    if p.exists() and not force:
        old = _read_json(p)
        if old.get("demo_sha256") == sha and old.get("good_indices") is not None: return old
    rep = analyze_run(name, **opts)
    rep.update({"demo_sha256": sha,
        "demo_file": str((DEMOS / name / "demo.jsonl").relative_to(ROOT)) if (DEMOS / name / "demo.jsonl").exists() else "",
        "created_at": _now(), "cache_img": (CACHE / f"{name}_img_320x180.npy").exists(),
        "cache_mask": (CACHE / f"{name}_mask_320x180.npy").exists()})
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep

def load_manifest(name: str, rebuild: bool = False, **opts: Any) -> dict:
    p = manifest_path(name); sha = _demo_sha(name)
    if p.exists() and not rebuild:
        m = _read_json(p)
        if m.get("demo_sha256") == sha and isinstance(m.get("good_indices"), list): return m
    return build_manifest(name, force=True, **opts)

def _race_labels(name: str):
    _rows, race = load_demo_rows(name)
    steer = np.array([float(r.get("right",0)) - float(r.get("left",0)) for r in race], np.float32)
    return race, steer

def stratified_replay(history_runs: list[str], target: int, seed: int = 42,
                      allow_legacy: bool = True, force_rebuild: bool = False) -> dict:
    strata: dict[str, list[tuple[str, int]]] = {}
    used_runs = []
    if target <= 0 or not history_runs:
        return {"indices": {}, "count": 0, "available": 0, "strata": {}, "runs": []}
    for name in history_runs:
        m = load_manifest(name, rebuild=force_rebuild)
        if not m.get("usable") or (m.get("legacy_panel") and not allow_legacy): continue
        race, steer = _race_labels(name)
        if len(race) != m.get("race_frames"):
            m = load_manifest(name, rebuild=True)
            if not m.get("usable") or (m.get("legacy_panel") and not allow_legacy): continue
            race, steer = _race_labels(name)
        used_runs.append(name)
        for i in m["good_indices"]:
            if i >= len(race): continue
            sb = "L" if steer[i] < 0 else ("R" if steer[i] > 0 else "S")
            db = "Drift" if race[i].get("drift") else "Grip"
            strata.setdefault(f"{db}/{sb}", []).append((name, i))
    total_avail = sum(len(v) for v in strata.values())
    n_take = min(max(0, int(target)), total_avail)
    rng = np.random.default_rng(seed); keys = sorted(strata); quotas = {}
    if n_take > 0:
        raw = {k: n_take * len(strata[k]) / total_avail for k in keys}
        quotas = {k: int(math.floor(raw[k])) for k in keys}
        for k in sorted(keys, key=lambda x: raw[x] - quotas[x], reverse=True)[:n_take - sum(quotas.values())]: quotas[k] += 1
    picked: dict[str, list[int]] = {}; srep = {}
    for k in keys:
        arr = strata[k]; q = quotas.get(k, 0); srep[k] = {"available": len(arr), "sampled": q}
        if q <= 0: continue
        sel = rng.choice(len(arr), size=min(q, len(arr)), replace=False)
        for idx in np.atleast_1d(sel):
            run, i = arr[int(idx)]; picked.setdefault(run, []).append(int(i))
    for run in picked: picked[run] = sorted(set(picked[run]))
    return {"indices": picked, "count": sum(len(v) for v in picked.values()), "available": total_avail, "strata": srep, "runs": used_runs}

def split_new_indices(name: str, good_indices: list[int], val_ratio: float, seed: int = 42):
    arr = np.array(good_indices, dtype=np.int64)
    if len(arr) == 0: return [], []
    n_val = int(round(len(arr) * max(0.0, min(val_ratio, 0.9))))
    if len(arr) > 5 and n_val == 0 and val_ratio > 0: n_val = 1
    if n_val <= 0: return sorted(arr.tolist()), []
    if n_val >= len(arr): return [], sorted(arr.tolist())
    rng = np.random.default_rng(seed + zlib.crc32(name.encode("utf-8")))
    perm = rng.permutation(arr)
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())

def composite_score(va: dict) -> float:
    mae = va.get("steer_mae")
    if mae is None or not math.isfinite(float(mae)): return 1e9
    df1 = va.get("drift_f1"); df1 = 0.0 if (df1 is None or not math.isfinite(float(df1))) else float(df1)
    return float(mae) - 0.02 * df1

def normalize_race_metrics(obj: Any) -> dict:
    out = {"races": None, "finished": None, "finish_rate": None, "collisions": None, "best_lap_s": None}
    if obj is None: return out
    if isinstance(obj, list): return normalize_race_metrics({"rounds": obj})
    if not isinstance(obj, dict): return out
    rounds = obj.get("rounds") if isinstance(obj.get("rounds"), list) else None
    if rounds:
        fr = [bool(r.get("finished") or r.get("finish") or r.get("race_finished")) for r in rounds]
        laps = [float(r.get("lap_s", r.get("lap_time"))) for r in rounds if r.get("lap_s", r.get("lap_time")) is not None]
        cols = [float(r.get("collisions", r.get("collision_count", r.get("crashes", 0))) or 0) for r in rounds]
        out.update(races=len(rounds), finished=sum(fr), finish_rate=round(sum(fr)/max(1,len(rounds)),4), collisions=round(sum(cols),3), best_lap_s=min(laps) if laps else None)
        return out
    def _get(*keys):
        for k in keys:
            if k in obj and obj[k] is not None: return obj[k]
        return None
    races = _get("races", "total", "n"); finished = _get("finished", "finish_count"); fr = _get("finish_rate")
    if fr is None and races and finished is not None: fr = float(finished) / max(1, int(races))
    cols = _get("collisions", "collision_count", "crashes"); lap = _get("best_lap_s", "best_lap", "lap_time")
    out.update(races=int(races) if races is not None else None, finished=int(finished) if finished is not None else None, finish_rate=round(float(fr),4) if fr is not None else None, collisions=float(cols) if cols is not None else None, best_lap_s=float(lap) if lap is not None else None)
    return out

def race_gate(cand_live, base_live, require_live: bool = False):
    notes = []; c = normalize_race_metrics(cand_live); b = normalize_race_metrics(base_live)
    missing = [k for k in ("finish_rate", "collisions", "best_lap_s") if c.get(k) is None]
    if missing:
        if require_live: return False, [f"missing_live_metrics:{chr(44).join(missing)}"]
        return True, [f"live_metrics_not_provided(missing:{chr(44).join(missing)})"]
    if b.get("finish_rate") is None or b.get("collisions") is None or b.get("best_lap_s") is None:
        if require_live: return False, ["missing_baseline_live_metrics"]
        return True, ["baseline_live_metrics_unavailable"]
    ok = True
    if c["finish_rate"] < b["finish_rate"] - 0.02: ok = False; notes.append(f"finish_rate_regressed:{c['finish_rate']}<{b['finish_rate']}-0.02")
    if c["collisions"] > b["collisions"]: ok = False; notes.append(f"collisions_increased:{c['collisions']}>{b['collisions']}")
    if c["best_lap_s"] > b["best_lap_s"] + 1e-6: ok = False; notes.append(f"best_lap_slower:{c['best_lap_s']}>{b['best_lap_s']}")
    if ok: notes.append("live_gate_pass")
    return ok, notes

def promotion_gate(cand: dict, base: dict | None, cand_live=None, base_live=None, require_live: bool = False) -> dict:
    reasons = []; notes = []
    cscore = composite_score(cand); bscore = composite_score(base) if base else None
    mae = cand.get("steer_mae")
    if mae is None or not math.isfinite(float(mae)): reasons.append("candidate_steer_mae_invalid")
    std = cand.get("steer_pred_std")
    if std is None or float(std) <= 0.05: reasons.append(f"candidate_pred_collapsed(std={std})")
    lag = cand.get("lag_frames")
    if lag is None or abs(int(lag)) > 5: reasons.append(f"candidate_lag_out_of_range({lag})")
    if base is None: notes.append("no_baseline_offline_metrics")
    else:
        bmae = base.get("steer_mae")
        if bmae is None or not math.isfinite(float(bmae)): reasons.append("baseline_steer_mae_invalid")
        else:
            if cscore >= bscore - 1e-9: reasons.append(f"not_improved(score {cscore:.4f} >= {bscore:.4f})")
            if float(mae) > float(bmae) * 1.02 + 1e-9: reasons.append(f"steer_mae_regressed({float(mae):.4f}>{float(bmae)*1.02:.4f})")
        bdir = base.get("dir_acc_moving"); cdir = cand.get("dir_acc_moving")
        if bdir is not None and cdir is not None and math.isfinite(float(bdir)) and math.isfinite(float(cdir)):
            if float(cdir) < float(bdir) - 0.03: reasons.append(f"dir_acc_moving_regressed({cdir}<{bdir}-0.03)")
        bdf = base.get("drift_f1"); cdf = cand.get("drift_f1")
        if bdf is not None and cdf is not None and math.isfinite(float(bdf)) and math.isfinite(float(cdf)):
            if float(cdf) < float(bdf) - 0.05: reasons.append(f"drift_f1_regressed({cdf}<{bdf}-0.05)")
    live_ok, live_notes = race_gate(cand_live, base_live, require_live=require_live)
    notes.extend(live_notes)
    if not live_ok: reasons.extend(live_notes)
    return {"pass": len(reasons) == 0, "reasons": reasons, "notes": notes,
            "cand_score": round(cscore,5), "base_score": round(bscore,5) if bscore is not None else None}

def load_registry(path: Path | str = REGISTRY) -> dict:
    reg = _read_json(Path(path))
    if not isinstance(reg.get("versions"), list): reg["versions"] = []
    reg.setdefault("best_version", None)
    return reg

def _sanitize_json(obj):
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, dict): return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_sanitize_json(v) for v in obj]
    try:
        import numpy as _np
        if isinstance(obj, _np.generic): return _sanitize_json(obj.item())
    except Exception:
        pass
    return obj

def save_registry(reg: dict, path: Path | str = REGISTRY) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); reg["updated_at"] = _now()
    p.write_text(json.dumps(_sanitize_json(reg), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def new_version_id(mode: str, version_dir: Path | str = VERSIONS) -> str:
    d = Path(version_dir); d.mkdir(parents=True, exist_ok=True)
    base = f"{time.strftime('%Y%m%d_%H%M%S')}_{mode}"; vid = base; k = 1
    while (d / f"{vid}.pt").exists(): k += 1; vid = f"{base}_{k}"
    return vid

def register_version(checkpoint: dict, entry: dict, registry_path=REGISTRY, versions_dir=VERSIONS):
    import torch
    d = Path(versions_dir); d.mkdir(parents=True, exist_ok=True)
    mode = str(entry.get("mode") or checkpoint.get("mode") or "full")
    vid = new_version_id(mode, d); created = _now()
    ck = dict(checkpoint); ck.update(version=vid, mode=mode, created_at=created)
    vp = d / f"{vid}.pt"; torch.save(ck, vp)
    e = dict(entry); e.update(version=vid, mode=mode, created_at=created, checkpoint=str(vp))
    try: e["checkpoint"] = str(vp.relative_to(ROOT))
    except ValueError: pass
    reg = load_registry(registry_path); reg["versions"].append(e); reg["latest_version"] = vid
    save_registry(reg, registry_path)
    return vid, vp, reg

def find_version(reg: dict, version: str):
    for e in reg.get("versions", []):
        if e.get("version") == version: return e
    return None

def promote_version(version: str, registry_path=REGISTRY, best_path=BEST_MODEL, versions_dir=VERSIONS):
    import torch
    reg = load_registry(registry_path); e = find_version(reg, version)
    if e is None: raise KeyError(f"version not found: {version}")
    vp = Path(e.get("checkpoint", ""))
    if not vp.is_absolute(): vp = ROOT / vp
    if not vp.exists(): vp = Path(versions_dir) / f"{version}.pt"
    if not vp.exists(): raise FileNotFoundError(str(vp))
    bp = Path(best_path); bp.parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(vp, map_location="cpu", weights_only=False)
    shutil.copyfile(vp, bp); e["promoted"] = True; e["status"] = "best"; e["promoted_at"] = _now()
    reg["best_version"] = version; reg["best_path"] = str(bp); save_registry(reg, registry_path); return bp

def mark_version(version: str, status: str, fields: dict | None = None, registry_path=REGISTRY) -> None:
    reg = load_registry(registry_path); e = find_version(reg, version)
    if e is None: return
    e["status"] = status
    if fields: e.update(fields)
    save_registry(reg, registry_path)

def rollback_version(version: str, registry_path=REGISTRY, best_path=BEST_MODEL, versions_dir=VERSIONS):
    reg = load_registry(registry_path); prev = reg.get("best_version")
    bp = promote_version(version, registry_path, best_path, versions_dir)
    reg = load_registry(registry_path)
    reg.setdefault("rollback_history", []).append({"at": _now(), "from": prev, "to": version})
    reg["best_version"] = version; save_registry(reg, registry_path); return bp

def _entry_drift_duty(entry: dict):
    ds = entry.get("data_stats") if isinstance(entry.get("data_stats"), dict) else {}
    return float(ds["drift_duty"]) if ds.get("drift_duty") is not None else None

def full_train_triggers(new_runs=None, registry_path=REGISTRY, thresholds=None) -> dict:
    th = {"min_new_runs": 3, "min_new_good_frames": 3000, "metric_drop": 0.03, "style_shift": 0.15, "min_new_runs_for_style": 2}
    if thresholds: th.update(thresholds)
    reg = load_registry(registry_path); versions = reg.get("versions", [])
    full_versions = [v for v in versions if v.get("mode") == "full"]
    last_full = full_versions[-1] if full_versions else None
    seen = set()
    for v in full_versions:
        for r in (v.get("runs") or []): seen.add(r)
    triggers = []; evidence: dict[str, Any] = {"thresholds": th, "new_runs": [], "new_good_frames": 0, "new_laps_est": 0}
    if not last_full: triggers.append("no_full_training_yet")
    if new_runs is None:
        new_runs = [d.name for d in sorted(DEMOS.iterdir()) if d.is_dir() and (d/"demo.jsonl").exists() and d.name not in seen] if DEMOS.exists() else []
    usable_new = []; total_good = 0; drift_duties = []; laps = 0
    for name in new_runs:
        if not (DEMOS / name / "demo.jsonl").exists(): continue
        m = load_manifest(name)
        if not m.get("usable"): continue
        usable_new.append(name); n_good = int(m.get("good_frames") or len(m.get("good_indices", []))); total_good += n_good
        meta = m.get("meta", {})
        if meta.get("laps"): laps += int(meta["laps"])
        elif meta.get("lap_s"): laps += 1
        elif meta.get("duration_s"): laps += max(1, int(float(meta["duration_s"]) / 35.0))
        else: laps += 1 if n_good >= 400 else 0
        _r, race = load_demo_rows(name)
        if race: drift_duties.append(sum(1 for r in race if r.get("drift")) / len(race))
        evidence["new_runs"].append({"run": name, "good_frames": n_good, "tier": m.get("tier"), "label_source": m.get("label_source")})
    evidence.update(new_good_frames=total_good, usable_new_runs=usable_new, new_laps_est=laps)
    if len(usable_new) >= th["min_new_runs"] or total_good >= th["min_new_good_frames"]:
        triggers.append(f"new_data_accumulated(runs={len(usable_new)},frames={total_good})")
    if drift_duties and len(usable_new) >= th["min_new_runs_for_style"]:
        new_d = float(np.mean(drift_duties)); ref_d = _entry_drift_duty(last_full) if last_full else None
        if ref_d is not None and abs(new_d - ref_d) >= th["style_shift"]: triggers.append(f"style_shift(drift_duty {ref_d:.2f}->{new_d:.2f})")
        evidence["drift_duty_new"] = round(new_d, 4); evidence["drift_duty_last_full"] = ref_d
    if reg.get("best_version") and versions:
        best_e = find_version(reg, reg["best_version"]); latest = versions[-1]
        if best_e and latest is not best_e:
            bm = best_e.get("metrics") or {}; lm = latest.get("metrics") or {}
            b_mae = bm.get("steer_mae"); l_mae = lm.get("steer_mae"); b_f1 = bm.get("drift_f1"); l_f1 = lm.get("drift_f1"); degraded = False
            if b_mae and l_mae and float(l_mae) > float(b_mae) * (1 + th["metric_drop"]): degraded = True; triggers.append(f"metric_degraded(steer_mae {b_mae:.4f}->{l_mae:.4f})")
            if b_f1 and l_f1 and math.isfinite(float(b_f1)) and math.isfinite(float(l_f1)) and float(l_f1) < float(b_f1) * (1 - th["metric_drop"]): degraded = True; triggers.append(f"metric_degraded(drift_f1 {b_f1:.3f}->{l_f1:.3f})")
            evidence["degraded"] = degraded
    if last_full:
        sig = last_full.get("model_signature")
        if sig is not None and reg.get("current_model_signature") and sig != reg.get("current_model_signature"): triggers.append("model_signature_changed")
    return {"should_full": bool(triggers), "triggers": triggers, "evidence": evidence}