"""Windows 自带 OCR（WinRT），用来读 HUD 上的圈速。

不引入 easyocr/paddle 这种带模型的依赖：`winsdk` 直接调系统 OCR 引擎，
纯本地、无额外下载、~10MB。

    t = read_lap_timer(frame)      # 1280x800 BGR -> 秒(浮点) 或 None
"""
from __future__ import annotations

import asyncio
import io
import re

import cv2
import numpy as np

try:
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
    OK = True
except Exception:  # noqa: BLE001
    OK = False

# 计时区（1280x800 坐标）：右上角「时间 00'30"97」
TIMER_BOX = (1040, 8, 1280, 56)


def _engine():
    for lang in ("en-US", "zh-Hans-CN"):
        try:
            e = OcrEngine.try_create_from_language(Language(lang))
            if e:
                return e
        except Exception:  # noqa: BLE001
            pass
    return OcrEngine.try_create_from_user_profile_languages()


async def _ocr_async(png: bytes) -> str:
    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(png)
    await writer.store_async()
    await writer.flush_async()
    stream.seek(0)
    dec = await BitmapDecoder.create_async(stream)
    bmp = await dec.get_software_bitmap_async()
    eng = _engine()
    if eng is None:
        return ""
    res = await eng.recognize_async(bmp)
    return res.text


def ocr_text(img: np.ndarray) -> str:
    if not OK:
        return ""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    try:
        return asyncio.run(_ocr_async(buf.tobytes()))
    except Exception:  # noqa: BLE001
        return ""


def parse_clock(s: str) -> float | None:
    """把 mm'ss"cc / 00'30"97 / 1'02"11 解析成秒。"""
    if not s:
        return None
    t = s.replace("’", "'").replace("”", '"').replace("“", '"').replace(" ", "")
    m = re.search(r"(\d+)\s*['′]\s*(\d+)\s*[^0-9]{0,2}\s*(\d{1,3})", t)
    if m:
        mm, ss, cc = int(m.group(1)), int(m.group(2)), int(m.group(3))
        frac = cc / (100 if len(m.group(3)) == 2 else 1000)
        return mm * 60 + ss + frac
    m = re.search(r"(\d{1,2})\s*['′]\s*(\d{2})\b", t)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    return None


def read_lap_timer(img: np.ndarray) -> float | None:
    if img.shape[1] < 1280:
        img = cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = TIMER_BOX
    crop = img[y1:y2, x1:x2]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    return parse_clock(ocr_text(crop))


if __name__ == "__main__":
    import sys

    p = sys.argv[1] if len(sys.argv) > 1 else "data/frames/after_drive3.png"
    im = cv2.imread(p)
    print("可用:", OK)
    x1, y1, x2, y2 = TIMER_BOX
    c = cv2.resize(im[y1:y2, x1:x2], None, fx=3, fy=3)
    print("OCR:", repr(ocr_text(c)))
    print("秒:", read_lap_timer(im))
