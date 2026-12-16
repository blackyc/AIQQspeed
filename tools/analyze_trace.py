"""分析 live_trace_*.jsonl：速度语义（CCoreKart+0x124 的 vx,vy）、车辆几何、位置差分一致性。"""
import json, math, sys, statistics as st

def main(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    corr_pairs = []
    spd_chassis = []
    spd_deriv = []
    for r in rows[1:]:
        v = r['chassis']['v124']
        spd_chassis.append(math.hypot(v[0], v[1]))
        d = r['pos_deriv']
        if d:
            spd_deriv.append(math.hypot(d[0], d[1]))
    # 相关性 vx,vy vs 位移差分
    vx = [r['chassis']['v124'][0] for r in rows[1:] if r['pos_deriv']]
    vy = [r['chassis']['v124'][1] for r in rows[1:] if r['pos_deriv']]
    dx = [r['pos_deriv'][0] for r in rows[1:] if r['pos_deriv']]
    dy = [r['pos_deriv'][1] for r in rows[1:] if r['pos_deriv']]
    def corr(a, b):
        ma, mb = st.mean(a), st.mean(b)
        num = sum((x-ma)*(y-mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b))
        return num/den if den else 0.0
    # 车辆几何
    w = rows[0]['wheels']
    def dist(a, b): return math.dist(a, b)
    # 质心到 chassis
    center_off = []
    for r in rows:
        ws = r['wheels']; c = [sum(p[i] for p in ws)/4 for i in range(3)]
        center_off.append(dist(c, [r['chassis']['x'], r['chassis']['y'], r['chassis']['z']]))
    # 最高速时刻
    idx = max(range(len(spd_chassis)), key=lambda i: spd_chassis[i])
    res = {
        'samples': len(rows),
        'duration_s': rows[-1]['t'] - rows[0]['t'],
        'speed_model': {'field': 'CCoreKart+0x124[0:2] = (vx, vy) world horizontal velocity',
                        'v124[2]': 'constant -2.66 (gravity-axis constant, not speed)',
                        'unit': 'm/s (game world unit/s)'},
        'speed_chassis': {'min': min(spd_chassis), 'max': max(spd_chassis), 'mean': st.mean(spd_chassis)},
        'speed_pos_deriv': {'min': min(spd_deriv), 'max': max(spd_deriv), 'mean': st.mean(spd_deriv)},
        'corr_vx_dx': corr(vx, dx), 'corr_vy_dy': corr(vy, dy),
        'peak': {'n': rows[idx+1]['n'], 't': rows[idx+1]['t'], 'speed': spd_chassis[idx]},
        'car_geometry': {'wheel_dist_0_1': dist(w[0], w[1]), 'wheel_dist_0_2': dist(w[0], w[2]),
                         'wheel_dist_0_3': dist(w[0], w[3]), 'wheel_dist_1_2': dist(w[1], w[2]),
                         'wheel_dist_2_3': dist(w[2], w[3]),
                         'centroid_to_chassis_median': st.median(center_off),
                         'z_ground': st.median([r['chassis']['z'] for r in rows])},
        'collision': {'d4_last_eq_speed': 'd4[3] equals -|v| copy', 'c8_dup': 'c8[3:6] == v124[0:3]'},
    }
    out = path.rsplit('.', 1)[0] + '_analysis.json'
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/reports/live_trace_20261215_150627.jsonl')