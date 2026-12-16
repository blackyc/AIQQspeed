"""从运行中的游戏内存读取地图名表，输出 data/reports/map_table.json。
表基址 0xD896C9D8，每项 0x30 字节 GBK 字符串。"""
import json, re, sys, argparse
sys.path.insert(0, 'tools')
from rs_mcp import RsMcp, read_bytes, set_target

BASE = 0xD896C9D8
STRIDE = 0x30
MAX = 200

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pid', type=int, default=14716)
    ap.add_argument('--out', default='data/reports/map_table.json')
    a = ap.parse_args()
    m = RsMcp(); set_target(m, a.pid)
    blob = read_bytes(m, BASE, STRIDE * MAX)
    entries = []
    for i in range(MAX):
        raw = blob[i*STRIDE:(i+1)*STRIDE].split(b'\x00', 1)[0]
        if not raw:
            break
        try:
            s = raw.decode('gbk')
        except UnicodeDecodeError:
            break
        if not re.search(r'[\u4e00-\u9fff]', s) and not re.match(r'^[A-Za-z0-9_ ()-]+$', s):
            break
        entries.append({'index': i, 'addr': hex(BASE + i*STRIDE), 'name': s})
    json.dump({'base': hex(BASE), 'stride': STRIDE, 'encoding': 'gbk', 'count': len(entries), 'entries': entries},
              open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('maps', len(entries), '->', a.out)

if __name__ == '__main__':
    main()