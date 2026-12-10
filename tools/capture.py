"""客户端区域截图：win32 窗口 client rect -> 屏幕坐标 -> mss 抓帧。"""
import time
from pathlib import Path

import mss
import numpy as np
import win32gui
import win32ui

HWND = None


def find_hwnd(title_kw="QQ飞车"):
    res = []

    def cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and title_kw in win32gui.GetWindowText(hwnd):
            res.append(hwnd)

    win32gui.EnumWindows(cb, None)
    return res[0] if res else None


def client_box(hwnd):
    l, t, r, b = win32gui.GetClientRect(hwnd)
    sx, sy = win32gui.ClientToScreen(hwnd, (l, t))
    return sx, sy, abs(r - l), abs(b - t)


def grab_screen(box):
    x, y, w, h = box
    with mss.mss() as sct:
        shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
    return np.array(shot)[:, :, :3][:, :, ::-1]  # BGRA -> BGR


def grab_printwindow(hwnd):
    l, t, r, b = win32gui.GetClientRect(hwnd)
    w, h = r - l, b - t
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bmp)
    import ctypes

    ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)
    info = bmp.GetInfo()
    buf = bmp.GetBitmapBits(True)
    img = np.frombuffer(buf, dtype=np.uint8).reshape(info["bmHeight"], info["bmWidth"], 4)[:, :, :3].copy()
    win32gui.DeleteObject(bmp.GetHandle())
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwnd_dc)
    return img, ok


if __name__ == "__main__":
    import sys

    hwnd = find_hwnd()
    print("hwnd", hwnd, "title", win32gui.GetWindowText(hwnd))
    box = client_box(hwnd)
    print("client box on screen", box)
    out = Path("data/captures")
    out.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H%M%S")
    img = grab_screen(box)
    import cv2

    cv2.imwrite(str(out / f"screen_{ts}.png"), img)
    print("screen grab", img.shape)
    pimg, ok = grab_printwindow(hwnd)
    cv2.imwrite(str(out / f"printwindow_{ts}.png"), pimg)
    print("printwindow", pimg.shape, "ok=", ok)
