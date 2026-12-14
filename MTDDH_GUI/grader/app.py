"""Tkinter GUI for running and scoring my_prediction.py on an image folder."""
from __future__ import annotations

import datetime as dt
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import core
from .worker import detect_submission

APP_NAME = "MTDDH 關鍵點 Demo 評分"
VERSION = "1.0.0"
APP_DIR = Path(__file__).resolve().parents[1]
LOAD_TIMEOUT = 300
IMAGE_TIMEOUT = 60
MAX_TIMEOUTS = 3

COLOR_GT = (0, 200, 0)
COLOR_PRED = (255, 40, 40)
COLOR_LINE = (255, 210, 0)


def auto_find_submission(cli_path: str | None) -> Path | None:
    cands = [Path(cli_path)] if cli_path else []
    cands.append(APP_DIR)
    for c in cands:
        if c.is_dir() and detect_submission(c)["mode"]:
            return c.resolve()
    return None


def fmt(v, pct=False, digits=4):
    if v is None:
        return "—"
    return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"


class WorkerRun:

    def __init__(self, submission: Path, images: list[Path], events: queue.Queue):
        self.events = events
        self.tmp = Path(tempfile.mkdtemp(prefix="mtddh_grader_"))
        self.img_dir = self.tmp / "images"
        self.img_dir.mkdir()
        for p in images:
            shutil.copy2(p, self.img_dir / p.name)
        self.proto = self.tmp / "proto.jsonl"
        self.log = self.tmp / "worker_log.txt"
        self.proto.touch()
        args = ["--submission", str(submission), "--images", str(self.img_dir),
                "--proto", str(self.proto), "--log", str(self.log), "--device", "auto"]
        cmd = [sys.executable, "-m", "grader", "--worker"] + args
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_OFFLINE="1")
        env["PYTHONPATH"] = str(APP_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(cmd, cwd=str(submission), creationflags=flags, env=env,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _kill(self):
        if self.proc.poll() is None:
            self.proc.kill()

    def _watch(self):
        load_to, img_to = LOAD_TIMEOUT, IMAGE_TIMEOUT
        phase, current, since = "load", None, time.monotonic()
        buf = b""
        ended = False

        def drain(f):
            nonlocal buf, phase, current, since, ended
            buf += f.read()
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                ev = json.loads(line.decode("utf-8"))
                t = ev["type"]
                if t == "loaded":
                    phase, since = "run", time.monotonic()
                elif t == "start":
                    current, since = ev["image"], time.monotonic()
                elif t in ("pred", "error"):
                    current = None
                self.events.put(ev)
                if t in ("done", "fatal"):
                    ended = True

        try:
            with open(self.proto, "rb") as f:
                while not ended:
                    drain(f)
                    if ended:
                        break
                    elapsed = time.monotonic() - since
                    if phase == "load" and elapsed > load_to:
                        self._kill()
                        self.events.put({"type": "fatal", "stage": "load",
                                         "message": f"載入模型超過 {load_to:.0f} 秒，已終止"})
                        break
                    if phase == "run" and current and elapsed > img_to:
                        self._kill()
                        self.events.put({"type": "timeout", "image": current,
                                         "message": f"單張推論超過 {img_to:.0f} 秒，已終止"})
                        break
                    if self.proc.poll() is not None:
                        time.sleep(0.3)
                        drain(f)
                        if not ended:
                            self.events.put({"type": "fatal", "stage": phase,
                                             "message": f"推論程序異常結束（exit code {self.proc.returncode}），"
                                                        "可能是記憶體不足或套件崩潰"})
                        break
                    time.sleep(0.15)
        except Exception as e:
            self.events.put({"type": "fatal", "stage": "grader", "message": f"評分端錯誤：{e}"})
        finally:
            self._kill()
            try:
                logtxt = self.log.read_text(encoding="utf-8", errors="replace") if self.log.exists() else ""
            except Exception:
                logtxt = ""
            self.events.put({"type": "finished", "log": logtxt})


class App(tk.Tk):
    def __init__(self, cli_submission=None, cli_data=None, autorun=False):
        super().__init__()
        self.title(f"{APP_NAME}  v{VERSION}")
        self.geometry("1360x860")
        self.minsize(1100, 700)
        self.events: queue.Queue = queue.Queue()
        self.run: WorkerRun | None = None
        self.results: dict[str, dict] = {}
        self.image_paths: dict[str, Path] = {}
        self.gts: dict[str, core.GroundTruth] = {}
        self._photo = None

        self.var_sub = tk.StringVar()
        self.var_data = tk.StringVar(value=cli_data or "")
        self.var_sub_info = tk.StringVar()
        self.var_summary = tk.StringVar(value="尚未評分")
        self.var_status = tk.StringVar(value="就緒")
        self._build()
        found = auto_find_submission(cli_submission)
        if found:
            self.set_submission(found)
        else:
            self.var_sub_info.set(f"找不到 my_prediction.py（應該放在 {APP_DIR}），或按「選擇…」指定所在資料夾。")
        self.after(150, self._poll)
        if autorun:
            self.after(800, self.start)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self):
        pad = dict(padx=4, pady=3)
        top = ttk.Frame(self); top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="預測程式位置").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(top, textvariable=self.var_sub, width=80).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(top, text="選擇…", command=self.choose_submission).grid(row=0, column=2, **pad)
        ttk.Button(top, text="重新偵測", command=lambda: self.set_submission(Path(self.var_sub.get()))).grid(row=0, column=3, **pad)
        ttk.Label(top, textvariable=self.var_sub_info, foreground="#0a5").grid(row=1, column=1, columnspan=3, sticky="w", padx=4)

        ttk.Label(top, text="測試資料夾").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(top, textvariable=self.var_data, width=80).grid(row=2, column=1, sticky="we", **pad)
        ttk.Button(top, text="選擇…", command=self.choose_data).grid(row=2, column=2, **pad)
        top.columnconfigure(1, weight=1)

        opt = ttk.Frame(self); opt.pack(fill="x", padx=8)
        self.btn_run = ttk.Button(opt, text="▶ 開始評分", command=self.start)
        self.btn_run.pack(side="left", padx=4)

        sumbar = ttk.Frame(self); sumbar.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(sumbar, textvariable=self.var_summary, font=("Microsoft JhengHei UI", 12, "bold")).pack(side="left")

        body = ttk.PanedWindow(self, orient="horizontal"); body.pack(fill="both", expand=True, padx=8, pady=4)
        left = ttk.Frame(body); body.add(left, weight=2)
        cols = ("image", "pck", "nme", "missing", "time", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        for c, t, w in zip(cols, ("影像", "PCK@0.05", "NME", "漏點", "秒", "狀態"), (210, 80, 80, 50, 60, 220)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w" if c in ("image", "status") else "center")
        self.tree.pack(fill="both", expand=True, side="top")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_selected())
        self.tree.tag_configure("err", foreground="#c00")

        self.kpt_tree = ttk.Treeview(left, columns=("k", "err", "nerr", "ok"), show="headings", height=9)
        for c, t, w in zip(("k", "err", "nerr", "ok"), ("關鍵點", "誤差(px)", "誤差/d", "PCK"), (150, 80, 80, 50)):
            self.kpt_tree.heading(c, text=t); self.kpt_tree.column(c, width=w, anchor="center")
        self.kpt_tree.pack(fill="x", side="top", pady=(6, 0))

        right = ttk.Frame(body); body.add(right, weight=3)
        self.canvas = tk.Canvas(right, background="#222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.show_selected())
        legend = ttk.Label(right, text="● 綠：GT　● 紅：預測　黃線：誤差　圓圈：PCK 容許半徑 0.05·d")
        legend.pack(anchor="w")

        logf = ttk.Frame(self); logf.pack(fill="x", padx=8, pady=(0, 4))
        self.log = tk.Text(logf, height=7, wrap="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview); self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="x", expand=True); sb.pack(side="right", fill="y")
        ttk.Label(self, textvariable=self.var_status, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def logln(self, msg: str):
        self.log.insert("end", f"[{dt.datetime.now():%H:%M:%S}] {msg}\n")
        self.log.see("end")

    def choose_submission(self):
        d = filedialog.askdirectory(title="選擇 my_prediction.py 所在的資料夾",
                                    initialdir=self.var_sub.get() or str(APP_DIR))
        if d:
            self.set_submission(Path(d))

    def set_submission(self, folder: Path):
        self.var_sub.set(str(folder))
        if not folder.is_dir():
            self.var_sub_info.set("資料夾不存在"); return
        info = detect_submission(folder)
        if info["mode"] == "my_prediction.py":
            self.var_sub_info.set(f"✔ 使用 {Path(info['script']).name} 的 predict()")
        else:
            self.var_sub_info.set("✘ " + info.get("message", "找不到繳交檔案"))
        self.logln(f"預測程式：{folder}  → {info['mode'] or '找不到'}")

    def choose_data(self):
        d = filedialog.askdirectory(title="選擇測試資料夾（內含 images 與 labels）",
                                    initialdir=self.var_data.get() or str(APP_DIR))
        if d:
            self.var_data.set(d)

    def start(self):
        sub = Path(self.var_sub.get())
        data = Path(self.var_data.get())
        if not sub.is_dir() or not detect_submission(sub)["mode"]:
            messagebox.showerror(APP_NAME, "找不到 my_prediction.py，請確認預測程式位置"); return
        if not data.is_dir():
            messagebox.showerror(APP_NAME, "請先選擇測試資料夾"); return
        img_dir = core.find_image_dir(data)
        images = core.list_images(img_dir)
        if not images:
            messagebox.showerror(APP_NAME, f"{img_dir} 內沒有影像"); return
        label_dir = core.find_label_dir(data)
        self.gts.clear(); self.results.clear(); self.image_paths = {p.name: p for p in images}
        self.tree.delete(*self.tree.get_children()); self.kpt_tree.delete(*self.kpt_tree.get_children())
        self.log.delete("1.0", "end")
        if label_dir is None:
            self.logln("⚠ 找不到 labels，只顯示預測、不計分")
        for p in images:
            if label_dir is not None:
                lp = label_dir / f"{p.stem}.txt"
                try:
                    w, h = core.read_image_size(p)
                    self.gts[p.name] = core.load_yolo_gt(lp, w, h)
                except FileNotFoundError:
                    self.logln(f"⚠ {p.name} 沒有對應標註，不計分")
                except Exception as e:
                    self.logln(f"⚠ {p.name} 標註無法讀取：{e}")
            self.tree.insert("", "end", iid=p.name, values=(p.name, "", "", "", "", "等待中"))
        self._sub = sub
        self._restart = False
        self._timeouts = 0
        self.logln(f"開始：{len(images)} 張影像，GT {len(self.gts)} 張；載入模型中…")
        self.var_status.set("載入模型中…")
        self.btn_run.configure(state="disabled")
        try:
            self.run = WorkerRun(sub, images, self.events)
        except Exception as e:
            messagebox.showerror(APP_NAME, f"無法啟動推論程序：{e}")
            self._finish_ui()

    def _finish_ui(self):
        self.btn_run.configure(state="normal")

    def _poll(self):
        try:
            while True:
                self._handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _handle(self, ev: dict):
        t = ev["type"]
        if t == "loaded":
            self.logln(f"模型已載入（{ev['mode']}，{ev.get('device')}，{ev.get('seconds')} 秒）")
            self.var_status.set("推論中…")
        elif t == "start":
            self.tree.set(ev["image"], "status", "推論中…")
        elif t == "pred":
            self._record(ev["image"], ev)
        elif t == "error":
            self.results[ev["image"]] = {"error": ev["message"], "seconds": None}
            self.tree.item(ev["image"], values=(ev["image"], "—", "—", "—", "—", "✘ " + ev["message"][:60]),
                           tags=("err",))
            self.logln(f"✘ {ev['image']}：{ev['message']}")
            if ev.get("traceback"):
                self.logln(ev["traceback"].rstrip())
            self._update_summary()
        elif t == "timeout":
            self.results[ev["image"]] = {"error": ev["message"], "seconds": None}
            self.tree.item(ev["image"], values=(ev["image"], "—", "—", "—", "—", "✘ 逾時"), tags=("err",))
            self._timeouts += 1
            self._update_summary()
            if self._timeouts >= MAX_TIMEOUTS:
                self.logln(f"✘ {ev['image']}：{ev['message']}；已連續逾時 {self._timeouts} 次，停止評分")
            else:
                self.logln(f"✘ {ev['image']}：{ev['message']}；重新載入模型，繼續其餘影像")
                self._restart = True
        elif t == "fatal":
            stage = {"load": "載入模型", "setup": "準備", "run": "推論"}.get(ev.get("stage"), ev.get("stage"))
            self.logln(f"✘ {stage}失敗：{ev['message']}")
            if ev.get("traceback"):
                self.logln(ev["traceback"].rstrip())
            self.var_status.set(f"{stage}失敗，詳見下方紀錄")
            messagebox.showerror(APP_NAME, f"{stage}失敗：\n{ev['message']}\n\n詳細錯誤請看視窗下方紀錄。")
        elif t == "done":
            self.var_status.set("完成")
            self.logln("全部完成")
        elif t == "finished":
            if ev.get("log", "").strip():
                self.logln("── 學生程式輸出 ──\n" + ev["log"].rstrip()[-6000:])
            remaining = [self.image_paths[i] for i in self.tree.get_children() if i not in self.results]
            if self._restart and remaining:
                self._restart = False
                self.var_status.set("重新載入模型中…")
                self.run = WorkerRun(self._sub, remaining, self.events)
                return
            for iid in self.tree.get_children():
                if iid not in self.results:
                    self.tree.set(iid, "status", "未執行")
            self._finish_ui()
            self._update_summary()
            if self.tree.get_children() and not self.tree.selection():
                self.tree.selection_set(self.tree.get_children()[0])

    def _record(self, name: str, ev: dict):
        try:
            pred, scores = core.normalize_prediction(ev)
        except ValueError as e:
            self.results[name] = {"error": f"輸出格式錯誤：{e}", "seconds": ev.get("seconds")}
            self.tree.item(name, values=(name, "—", "—", "—", "—", f"✘ 輸出格式錯誤：{e}"), tags=("err",))
            self.logln(f"✘ {name} 輸出格式錯誤：{e}")
            return
        rec = {"pred": pred, "scores": scores, "seconds": ev.get("seconds"), "error": None,
               "format_notes": self._format_notes(name, pred)}
        for n in rec["format_notes"]:
            self.logln(f"⚠ {name}：{n}")
        self.results[name] = rec
        self._score_one(name)
        if not self.tree.selection():
            self.tree.selection_set(name)

    def _format_notes(self, name, pred):
        notes = []
        pts = [p for p in pred if p is not None]
        if not pts:
            return ["8 個點全部是 None"]
        try:
            w, h = core.read_image_size(self.image_paths[name])
        except Exception:
            return notes
        if max(p[0] for p in pts) <= 1.0 and max(p[1] for p in pts) <= 1.0:
            notes.append("座標都 ≤ 1，像是正規化座標，請乘回原圖寬高")
        elif any(not (-0.05 * w <= p[0] <= 1.05 * w and -0.05 * h <= p[1] <= 1.05 * h) for p in pts):
            notes.append(f"有點超出影像範圍（{w}x{h}），請確認是原圖像素座標")
        elif max(w, h) > 900 and max(max(p[0], p[1]) for p in pts) < 660:
            notes.append("座標都在 640 以內，可能忘了把縮放後的座標還原回原圖")
        return notes

    def _score_one(self, name: str):
        rec = self.results[name]
        if rec.get("error"):
            return
        gt = self.gts.get(name)
        if gt is None:
            rec["score"] = None
            self.tree.item(name, values=(name, "—", "—", "—", fmt(rec["seconds"], digits=2), "✔ 無 GT（不計分）"))
            return
        s = core.score_image(rec["pred"], gt)
        rec["score"] = s
        notes = rec.get("format_notes", []) + s.notes
        status = "✔" + ("　⚠ " + "；".join(notes) if notes else "")
        self.tree.item(name, values=(name, fmt(s.pck, pct=True), fmt(s.nme), s.missing,
                                     fmt(rec["seconds"], digits=2), status), tags=())
        self._update_summary()

    def _scored(self):
        out = []
        for name, gt in self.gts.items():
            rec = self.results.get(name)
            if rec is None:
                continue
            if rec.get("error"):
                out.append(core.score_image([None] * core.NUM_KPTS, gt))
            elif rec.get("score") is not None:
                out.append(rec["score"])
        return out

    def _update_summary(self):
        scored = self._scored()
        if not scored:
            self.var_summary.set("尚未評分" if not self.results else f"已推論 {len(self.results)} 張（無 GT）")
            return
        s = core.summarize(scored)
        fails = sum(1 for r in self.results.values() if r.get("error"))
        self.var_summary.set(
            f"總體 PCK@0.05 = {fmt(s['pck_at_0_05'], pct=True)}　"
            f"NME = {fmt(s['nme'])}　漏點率 = {fmt(s['missing_rate'], pct=True)}　"
            f"（{s['images']}/{len(self.gts)} 張，{s['total_keypoints']} 點"
            f"{'，失敗 ' + str(fails) + ' 張' if fails else ''}）")

    def render_overlay(self, name: str) -> Image.Image:
        img = Image.open(self.image_paths[name]).convert("RGB")
        draw = ImageDraw.Draw(img)
        r = max(4, int(max(img.size) / 110))
        lw = max(2, r // 2)
        try:
            font = ImageFont.truetype("arial.ttf", r * 3)
        except Exception:
            font = ImageFont.load_default()
        gt = self.gts.get(name)
        rec = self.results.get(name, {})
        pred = rec.get("pred")
        if gt is not None and gt.norm_dist:
            rad = core.PCK_THRESHOLD * gt.norm_dist
            for i, (x, y) in enumerate(gt.points):
                if np.isnan(x):
                    continue
                draw.ellipse([x - rad, y - rad, x + rad, y + rad], outline=COLOR_GT, width=max(1, lw // 2))
        if gt is not None and pred:
            for i, p in enumerate(pred):
                if p is not None and not np.isnan(gt.points[i][0]):
                    draw.line([tuple(gt.points[i]), tuple(p)], fill=COLOR_LINE, width=lw)
        if gt is not None:
            for i, (x, y) in enumerate(gt.points):
                if not np.isnan(x):
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=COLOR_GT)
        if pred:
            for i, p in enumerate(pred):
                if p is None:
                    continue
                x, y = p
                draw.line([x - r * 1.5, y - r * 1.5, x + r * 1.5, y + r * 1.5], fill=COLOR_PRED, width=lw)
                draw.line([x - r * 1.5, y + r * 1.5, x + r * 1.5, y - r * 1.5], fill=COLOR_PRED, width=lw)
                draw.text((x + r * 2, y - r * 3), str(i), fill=COLOR_PRED, font=font)
        return img

    def show_selected(self):
        sel = self.tree.selection()
        self.canvas.delete("all")
        self.kpt_tree.delete(*self.kpt_tree.get_children())
        if not sel or sel[0] not in self.image_paths:
            return
        name = sel[0]
        try:
            img = self.render_overlay(name)
        except Exception as e:
            self.canvas.create_text(10, 10, anchor="nw", fill="white", text=f"無法顯示：{e}")
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        img.thumbnail((cw, ch), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo)
        rec = self.results.get(name, {})
        s = rec.get("score")
        if rec.get("error"):
            self.canvas.create_text(10, 10, anchor="nw", fill="#f66", text=rec["error"], font=("", 11, "bold"))
        for k in range(core.NUM_KPTS):
            if s is None:
                p = (rec.get("pred") or [None] * 8)[k]
                self.kpt_tree.insert("", "end", values=(f"{k} {core.KEYPOINT_NAMES[k]}",
                                                        "—" if p is None else f"({p[0]:.0f},{p[1]:.0f})", "—", "—"))
                continue
            if not s.counted[k]:
                vals = ("不計分", "", "")
            elif s.errors_px[k] is None:
                vals = ("漏點", "—", "✘")
            else:
                vals = (f"{s.errors_px[k]:.1f}", f"{s.errors_norm[k]:.4f}",
                        "✔" if s.errors_norm[k] <= core.PCK_THRESHOLD else "✘")
            self.kpt_tree.insert("", "end", values=(f"{k} {core.KEYPOINT_NAMES[k]}",) + vals)

    def _on_close(self):
        if self.run:
            self.run._kill()
        self.destroy()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--submission", help="my_prediction.py 所在資料夾")
    ap.add_argument("--data", help="測試資料夾（images/ + labels/）")
    ap.add_argument("--autorun", action="store_true", help="啟動後直接開始評分")
    args, _ = ap.parse_known_args(argv)
    App(args.submission, args.data, args.autorun).mainloop()
