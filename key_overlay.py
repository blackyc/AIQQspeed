import json
import os
import queue
import tkinter as tk
from pynput import keyboard


def load_config(path: str = "key_mapping.json") -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到配置文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_key(key) -> str | None:
    """将 pynput 捕获的按键统一映射为配置中的标准键名（如 W、Shift、Ctrl、Up）。"""
    if isinstance(key, keyboard.KeyCode):
        if key.char:
            ch = key.char.upper()
            # 处理部分组合键下 char 为控制字符的情况（如 Ctrl+E -> \x05）
            if len(ch) == 1 and ord(ch) < 32:
                return None
            return ch
        # 部分数字小键盘或虚拟键码兜底
        if key.vk is not None:
            if 65 <= key.vk <= 90:  # A-Z
                return chr(key.vk)
            if 48 <= key.vk <= 57:  # 0-9
                return chr(key.vk)
        return None

    if isinstance(key, keyboard.Key):
        mapping = {
            keyboard.Key.up: "Up",
            keyboard.Key.down: "Down",
            keyboard.Key.left: "Left",
            keyboard.Key.right: "Right",
            keyboard.Key.shift: "Shift",
            keyboard.Key.shift_l: "Shift",
            keyboard.Key.shift_r: "Shift",
            keyboard.Key.ctrl: "Ctrl",
            keyboard.Key.ctrl_l: "Ctrl",
            keyboard.Key.ctrl_r: "Ctrl",
            keyboard.Key.alt: "Alt",
            keyboard.Key.alt_l: "Alt",
            keyboard.Key.alt_r: "Alt",
            keyboard.Key.space: "Space",
            keyboard.Key.enter: "Enter",
            keyboard.Key.esc: "Esc",
            keyboard.Key.tab: "Tab",
        }
        return mapping.get(key)

    return None


class KeyOverlayApp:
    def __init__(self, config: dict):
        self.config = config
        self.overlay_cfg = config.get("overlay", {})
        self.actions = config.get("actions", [])

        self.transparent_color = self.overlay_cfg.get("transparent_color", "#010101")
        self.idle_bg = self.overlay_cfg.get("idle_bg", "#1E222A")
        self.idle_fg = self.overlay_cfg.get("idle_fg", "#A0A8B7")
        self.active_bg = self.overlay_cfg.get("active_bg", "#00C896")
        self.active_fg = self.overlay_cfg.get("active_fg", "#FFFFFF")
        self.border_color = self.overlay_cfg.get("border_color", "#343B48")
        self.font_family = self.overlay_cfg.get("font_family", "Microsoft YaHei")

        self.pressed_keys: set[str] = set()
        self.event_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.key_widgets: dict[str, list[tk.Label]] = {}
        self.action_cards: list[dict] = []

        self.root = tk.Tk()
        self.root.title(self.overlay_cfg.get("title", "Key Overlay"))
        self.root.overrideredirect(True)  # 无边框，方便直播/录屏叠加
        self.root.attributes("-topmost", True)  # 窗口置顶
        self.root.configure(bg=self.transparent_color)

        # Windows 透明色键支持，实现背景透明
        try:
            self.root.wm_attributes("-transparentcolor", self.transparent_color)
        except tk.TclError:
            pass

        self._drag_x = 0
        self._drag_y = 0

        self._build_ui()
        self._start_listener()
        self._poll_events()

    def _register_key_widget(self, key_name: str, widget: tk.Label):
        norm = key_name.strip().upper()
        # 兼容配置中的常见别名
        alias_map = {
            "CONTROL": "CTRL",
            "LSHIFT": "SHIFT",
            "RSHIFT": "SHIFT",
            "LCTRL": "CTRL",
            "RCTRL": "CTRL",
            "ARROWUP": "UP",
            "ARROWDOWN": "DOWN",
            "ARROWLEFT": "LEFT",
            "ARROWRIGHT": "RIGHT",
        }
        canonical = alias_map.get(norm, norm)
        self.key_widgets.setdefault(canonical, []).append(widget)

    def _build_ui(self):
        container = tk.Frame(self.root, bg=self.transparent_color, padx=8, pady=8)
        container.pack()

        # 顶部拖动条（按住可拖动位置，右键可退出）
        top_bar = tk.Frame(container, bg=self.idle_bg, padx=8, pady=4)
        top_bar.pack(fill="x", pady=(0, 6))
        title_lbl = tk.Label(
            top_bar,
            text="按住拖动 · 右键退出",
            bg=self.idle_bg,
            fg=self.idle_fg,
            font=(self.font_family, 9),
        )
        title_lbl.pack(side="left")

        for widget in (top_bar, title_lbl):
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_move)
            widget.bind("<Button-3>", lambda _e: self._quit())

        # 按键卡片列表
        for action in self.actions:
            name = action.get("name", "")
            primary = action.get("primary", "")
            secondary = action.get("secondary", "")

            row = tk.Frame(
                container,
                bg=self.border_color,
                padx=1,
                pady=1,
            )
            row.pack(fill="x", pady=3)

            inner = tk.Frame(row, bg=self.idle_bg, padx=10, pady=6)
            inner.pack(fill="both", expand=True)
            inner.bind("<ButtonPress-1>", self._on_drag_start)
            inner.bind("<B1-Motion>", self._on_drag_move)

            action_lbl = tk.Label(
                inner,
                text=name,
                width=8,
                anchor="w",
                bg=self.idle_bg,
                fg=self.idle_fg,
                font=(self.font_family, 10, "bold"),
            )
            action_lbl.pack(side="left", padx=(0, 8))
            action_lbl.bind("<ButtonPress-1>", self._on_drag_start)
            action_lbl.bind("<B1-Motion>", self._on_drag_move)

            key_boxes = []
            for k in (primary, secondary):
                if not k:
                    continue
                k_box = tk.Label(
                    inner,
                    text=k,
                    width=6,
                    bg="#2A303C",
                    fg="#DCE2EC",
                    font=(self.font_family, 10, "bold"),
                    padx=4,
                    pady=2,
                )
                k_box.pack(side="left", padx=3)
                self._register_key_widget(k, k_box)
                key_boxes.append(k_box)

            self.action_cards.append({
                "inner": inner,
                "action_lbl": action_lbl,
                "key_boxes": key_boxes,
            })

    def _on_drag_start(self, event):
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _on_drag_move(self, event):
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def _start_listener(self):
        def on_press(key):
            name = normalize_key(key)
            if name:
                self.event_queue.put(("press", name.upper()))

        def on_release(key):
            name = normalize_key(key)
            if name:
                self.event_queue.put(("release", name.upper()))

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.daemon = True
        self.listener.start()

    def _poll_events(self):
        changed = False
        while not self.event_queue.empty():
            kind, key_name = self.event_queue.get_nowait()
            if kind == "press" and key_name not in self.pressed_keys:
                self.pressed_keys.add(key_name)
                changed = True
            elif kind == "release" and key_name in self.pressed_keys:
                self.pressed_keys.remove(key_name)
                changed = True

        if changed:
            self._refresh_visuals()

        self.root.after(16, self._poll_events)  # ~60fps 刷新状态

    def _refresh_visuals(self):
        # 1. 重置所有单个按键标签
        for widgets in self.key_widgets.values():
            for w in widgets:
                w.configure(bg="#2A303C", fg="#DCE2EC")

        # 2. 高亮当前按下的按键
        for k in self.pressed_keys:
            for w in self.key_widgets.get(k, []):
                w.configure(bg=self.active_bg, fg=self.active_fg)

        # 3. 若某功能对应的第一/第二按键被按下，整行功能卡片也进入高亮状态
        for card in self.action_cards:
            is_any_active = any(
                box.cget("bg") == self.active_bg for box in card["key_boxes"]
            )
            bg = "#173B33" if is_any_active else self.idle_bg
            fg = self.active_fg if is_any_active else self.idle_fg
            card["inner"].configure(bg=bg)
            card["action_lbl"].configure(bg=bg, fg=fg)

    def _quit(self):
        if hasattr(self, "listener"):
            self.listener.stop()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    cfg = load_config("key_mapping.json")
    app = KeyOverlayApp(cfg)
    app.run()