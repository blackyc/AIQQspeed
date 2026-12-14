"""增量训练/版本管理/门禁/回放/全量触发的离线测试（不依赖 GPU 和完整数据缓存）。"""
from __future__ import annotations

import json
import math

import torch

from qqracing.il import incremental as inc


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')


def _mk_run(root, name, rows, speed=None, meta=None):
    d = root / 'data' / 'demos' / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / 'demo.jsonl').open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    if speed is not None:
        with (d / 'demo_spd.jsonl').open('w', encoding='utf-8') as f:
            for r in speed:
                f.write(json.dumps(r) + '\n')
    if meta is not None:
        _write_json(d / 'meta.json', meta)
    return d


def _row(i, steer=1, drift=0, rs=0.95):
    r = {'t': round(i / 60.0, 4), 'f': f'{i:06d}.jpg', 'rs': rs, 'accel': 1, 'drift': drift}
    if steer > 0:
        r['right'] = 1
    elif steer < 0:
        r['left'] = 1
    return r


def _setup_root(tmp_path, monkeypatch):
    root = inc.ROOT
    for attr in ('ROOT', 'DEMOS', 'CACHE', 'MANIFESTS', 'MODELS', 'VERSIONS', 'REGISTRY', 'BEST_MODEL'):
        src = getattr(inc, attr)
        val = tmp_path / src.relative_to(root) if src != root else tmp_path
        monkeypatch.setattr(inc, attr, val)


def test_split_new_indices_deterministic_and_disjoint():
    good = list(range(100))
    tr, va = inc.split_new_indices('r1', good, 0.15, seed=42)
    assert len(tr) + len(va) == 100
    assert set(tr).isdisjoint(va)
    tr2, va2 = inc.split_new_indices('r1', good, 0.15, seed=42)
    assert tr2 == tr and va2 == va
    tr0, va0 = inc.split_new_indices('r1', good, 0.0)
    assert va0 == [] and len(tr0) == 100


def test_composite_score_and_gate():
    assert math.isclose(inc.composite_score({'steer_mae': 0.1, 'drift_f1': 0.5}), 0.09)
    assert inc.composite_score({'steer_mae': float('nan')}) == 1e9
    base = {'steer_mae': 0.10, 'drift_f1': 0.80, 'dir_acc_moving': 0.95, 'steer_pred_std': 0.4, 'lag_frames': 0}
    better = {'steer_mae': 0.08, 'drift_f1': 0.80, 'dir_acc_moving': 0.95, 'steer_pred_std': 0.4, 'lag_frames': 0}
    g = inc.promotion_gate(better, base)
    assert g['pass'] is True
    worse = dict(better, steer_mae=0.12)
    g = inc.promotion_gate(worse, base)
    assert not g['pass'] and any('regressed' in r or 'not_improved' in r for r in g['reasons'])
    collapsed = dict(better, steer_pred_std=0.01)
    assert not inc.promotion_gate(collapsed, base)['pass']
    reg = inc.promotion_gate(dict(better, steer_mae=0.105, drift_f1=0.99), base)
    assert not reg['pass'] and any('steer_mae_regressed' in r for r in reg['reasons'])


def test_race_gate():
    off_base = {'steer_mae': 0.10, 'steer_pred_std': 0.4, 'lag_frames': 0}
    off_cand = {'steer_mae': 0.08, 'steer_pred_std': 0.4, 'lag_frames': 0}
    base_live = {'finish_rate': 0.9, 'collisions': 5, 'best_lap_s': 35.0}
    ok = inc.promotion_gate(off_cand, off_base,
                            cand_live={'finish_rate': 0.95, 'collisions': 5, 'best_lap_s': 34.5},
                            base_live=base_live)
    assert ok['pass'] is True
    bad = inc.promotion_gate(off_cand, off_base,
                             cand_live={'finish_rate': 0.8, 'collisions': 6, 'best_lap_s': 36.0},
                             base_live=base_live, require_live=True)
    assert not bad['pass'] and any('finish_rate' in r for r in bad['reasons'])
    missing = inc.promotion_gate(off_cand, off_base, require_live=True)
    assert not missing['pass'] and any('missing_live' in r for r in missing['reasons'])
    soft = inc.promotion_gate(off_cand, off_base)
    assert soft['pass'] is True and any('live_metrics_not_provided' in n for n in soft['notes'])


def test_registry_lifecycle_versions_rollback(tmp_path):
    reg_path = tmp_path / 'registry.json'; vdir = tmp_path / 'versions'; best = tmp_path / 'il_best.pt'
    ck = {'model': {'w': torch.zeros(2)}, 'kind': 'il'}
    v1, p1, reg = inc.register_version(ck, {'mode': 'full', 'metrics': {'steer_mae': 0.1}}, registry_path=reg_path, versions_dir=vdir)
    assert p1.exists() and 'full' in v1
    v2, p2, reg = inc.register_version(dict(ck), {'mode': 'finetune', 'metrics': {'steer_mae': 0.09}}, registry_path=reg_path, versions_dir=vdir)
    assert v2 != v1 and len(reg['versions']) == 2 and reg['latest_version'] == v2
    assert inc.promote_version(v1, registry_path=reg_path, best_path=best, versions_dir=vdir) == best
    assert torch.load(best, map_location='cpu', weights_only=False)['model']['w'].shape == (2,)
    reg = inc.load_registry(reg_path)
    assert reg['best_version'] == v1 and inc.find_version(reg, v1)['status'] == 'best'
    inc.rollback_version(v2, registry_path=reg_path, best_path=best, versions_dir=vdir)
    reg = inc.load_registry(reg_path)
    assert reg['best_version'] == v2 and reg['rollback_history'][-1]['from'] == v1
    assert inc.find_version(reg, 'missing') is None


def test_register_version_sanitizes_nan(tmp_path):
    reg_path = tmp_path / 'registry.json'; vdir = tmp_path / 'versions'
    ck = {'model': {}, 'kind': 'il'}
    vid, vp, _ = inc.register_version(ck, {'mode': 'finetune', 'metrics': {'steer_mae': float('nan'), 'drift_f1': float('inf')}},
                                      registry_path=reg_path, versions_dir=vdir)
    raw = reg_path.read_text(encoding='utf-8')
    assert 'NaN' not in raw and 'Infinity' not in raw
    e = inc.find_version(inc.load_registry(reg_path), vid)
    assert e['metrics']['steer_mae'] is None


def test_analyze_run_quality_filter(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    rows = [_row(0, 1), _row(1, 0), _row(2, -1), _row(3, 1, drift=1), _row(4, 1, rs=0.1)]
    # 速度文件：第 2 帧低速；第 5 帧急刹碰撞
    # 后 4 帧为赛内速度；第 2 帧低速
    _mk_run(tmp_path, 'r_good', rows, speed=None, meta={'run_id': 'r_good'})
    m = inc.analyze_run('r_good')
    assert m['race_frames'] == 4
    assert m['good_ratio'] > 0.5 and m['usable']
    # 低速帧与碰撞急减速窗口被剔除
    rows_low = [_row(i, 1) for i in range(10)]
    speed_low = [{'f': f'{i:06d}.jpg', 't': round(i/60.0, 4), 'spd': 5 if i == 2 else 100} for i in range(10)]
    _mk_run(tmp_path, 'r_low', rows_low, speed=speed_low, meta={'run_id': 'r_low'})
    ml = inc.analyze_run('r_low')
    assert 2 not in ml['good_indices'] and ml['excluded_reasons'].get('low_speed') == 1
    # 碰撞轨迹中的急减速窗口被剔除
    rows2 = [_row(i, 1) for i in range(10)]
    speed2 = [{'f': f'{i:06d}.jpg', 't': round(i/60.0, 4), 'spd': (100 if i < 4 else 10 if i < 6 else 100)} for i in range(10)]
    _mk_run(tmp_path, 'r_crash', rows2, speed=speed2, meta={'run_id': 'r_crash'})
    m2 = inc.analyze_run('r_crash')
    assert m2['collision_events'] and m2['excluded_reasons'].get('collision_proxy', 0) > 0
    # 元数据明确失败/碰撞的整段拒绝
    _mk_run(tmp_path, 'r_bad', rows, meta={'run_id': 'r_bad', 'finished': False})
    mb = inc.analyze_run('r_bad')
    assert mb['usable'] is False and mb['tier'] == 'rejected'


def test_stratified_replay(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    rows = [_row(i, -1 if i < 10 else (1 if i < 20 else 0), drift=1 if i < 10 else 0) for i in range(40)]
    d = _mk_run(tmp_path, 'hist', rows, meta={'run_id': 'hist'})
    out = inc.stratified_replay(['hist'], 12, seed=1)
    assert out['count'] == 12 and len(out['indices']['hist']) == 12
    assert set(out['strata']).issubset({f'{a}/{b}' for a in ('Drift', 'Grip') for b in ('L', 'S', 'R')})
    # 每种风格都存在时都应被抽中（分层不丢稀有风格）
    assert len([k for k, v in out['strata'].items() if v['sampled'] > 0]) >= 3
    none = inc.stratified_replay(['hist'], 0)
    assert none['count'] == 0


def test_full_train_triggers(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    reg_path = tmp_path / 'models' / 'registry.json'
    # 空注册表 -> 无全量记录
    res = inc.full_train_triggers([], registry_path=reg_path)
    assert res['should_full'] and 'no_full_training_yet' in res['triggers']
    # 有 3 个新优质 run 时触发数据累积
    for k in range(3):
        _mk_run(tmp_path, f'new{k}', [_row(i, 1, drift=i < 5) for i in range(400)], meta={'run_id': f'new{k}'})
    out = inc.full_train_triggers(['new0', 'new1', 'new2'], registry_path=reg_path)
    assert any('new_data_accumulated' in t for t in out['triggers'])
    assert out['evidence']['usable_new_runs'] == ['new0', 'new1', 'new2']
    # 有 full 记录后，无新数据则不触发
    reg = {'versions': [{'version': 'v_full', 'mode': 'full', 'runs': ['ref'],
                         'metrics': {'steer_mae': 0.1}, 'drift_f1': None,
                         'data_stats': {'drift_duty': 0.2}, 'model_signature': 'abc'}],
           'best_version': 'v_full', 'current_model_signature': 'abc'}
    _write_json(reg_path, reg)
    assert inc.full_train_triggers([], registry_path=reg_path)['should_full'] is False
    # 风格漂移（新数据 drift duty 0.0 vs full 0.6）触发
    reg['versions'][0]['data_stats']['drift_duty'] = 0.6
    _write_json(reg_path, reg)
    out2 = inc.full_train_triggers(['new0', 'new1'], registry_path=reg_path)
    assert any('style_shift' in t for t in out2['triggers'])
    # 最新版本退化 >3% 触发
    reg['versions'].append({'version': 'v_ft', 'mode': 'finetune', 'metrics': {'steer_mae': 0.12}})
    reg['latest_version'] = 'v_ft'
    _write_json(reg_path, reg)
    out3 = inc.full_train_triggers([], registry_path=reg_path)
    assert any('metric_degraded' in t for t in out3['triggers'])


def test_build_manifest_and_usable(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    _mk_run(tmp_path, 'r1', [_row(i, 1) for i in range(30)], meta={'run_id': 'r1', 'lap_s': 30.0})
    m = inc.build_manifest('r1', force=True)
    assert m['run'] == 'r1' and m['usable'] and len(m['good_indices']) == 30
    mp = inc.manifest_path('r1')
    assert mp.exists()
    # sha 未变时复用清单（不重建）
    m2 = inc.load_manifest('r1')
    assert m2['demo_sha256'] == m['demo_sha256']

