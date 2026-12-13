
"""
Pothole Detection UI (Tkinter + YOLO)

Install:
    pip install ultralytics opencv-python pillow

Run (from the folder containing best.pt):
    python pothole_ui.py
"""

import os
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

MODEL_PATH = "best.pt"
IMG_SIZE = 640
OUTPUT_DIR = os.path.join("runs", "detect", "ui_prediction")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

PREVIEW_W, PREVIEW_H = 900, 520


class PotholeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pothole Detection")
        self.root.geometry("960x760")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.model = None
        self.source_path = None
        self.conf = 0.25
        self.save_output = tk.BooleanVar(value=True)

        self.worker = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest_frame = None   # RGB numpy array
        self.stats = {"frame": 0, "total": 0, "current": 0, "max": 0, "fps": 0.0}
        self.status_msg = "Loading model..."
        self.finished_msg = None
        self.photo = None

        self.build_ui()
        threading.Thread(target=self.load_model, daemon=True).start()
        self.poll()

    # ---------- UI ----------
    def build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Button(top, text="Open video / image", command=self.choose_file).pack(side="left")
        self.file_label = ttk.Label(top, text="No file selected")
        self.file_label.pack(side="left", padx=10)

        controls = ttk.Frame(self.root, padding=(10, 0))
        controls.pack(fill="x")

        ttk.Label(controls, text="Confidence:").pack(side="left")
        self.conf_scale = ttk.Scale(controls, from_=0.05, to=0.95, value=self.conf,
                                    length=200, command=self.on_conf_change)
        self.conf_scale.pack(side="left", padx=8)
        self.conf_label = ttk.Label(controls, text=f"{self.conf:.2f}", width=5)
        self.conf_label.pack(side="left")

        ttk.Checkbutton(controls, text="Save output", variable=self.save_output).pack(side="left", padx=20)

        self.start_btn = ttk.Button(controls, text="Start detection", command=self.start, state="disabled")
        self.start_btn.pack(side="left", padx=5)
        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(controls, text="Open output folder", command=self.open_output).pack(side="right")

        self.preview = tk.Label(self.root, bg="#111", width=PREVIEW_W, height=PREVIEW_H)
        self.preview.config(width=PREVIEW_W, height=PREVIEW_H)
        self.preview.pack(padx=10, pady=10)
        # Use pixel sizing via an empty image so width/height are in pixels
        self.blank = ImageTk.PhotoImage(Image.new("RGB", (PREVIEW_W, PREVIEW_H), (17, 17, 17)))
        self.preview.config(image=self.blank)

        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill="x", padx=10)

        stats = ttk.Frame(self.root, padding=10)
        stats.pack(fill="x")
        self.stats_label = ttk.Label(stats, text="", font=("Segoe UI", 10))
        self.stats_label.pack(side="left")

        self.status_label = ttk.Label(self.root, text=self.status_msg, anchor="w", padding=(10, 0, 10, 10))
        self.status_label.pack(fill="x")

    def on_conf_change(self, value):
        self.conf = float(value)
        self.conf_label.config(text=f"{self.conf:.2f}")

    # ---------- Actions ----------
    def load_model(self):
        try:
            self.model = YOLO(MODEL_PATH)
            self.status_msg = "Model loaded. Select a video or image."
        except Exception as e:
            self.status_msg = f"Failed to load model: {e}"

    def choose_file(self):
        path = filedialog.askopenfilename(
            title="Select video or image",
            filetypes=[("Video / Image", "*.mp4 *.avi *.mov *.mkv *.wmv *.jpg *.jpeg *.png *.bmp *.webp"),
                       ("All files", "*.*")])
        if path:
            self.source_path = path
            self.file_label.config(text=os.path.basename(path))
            self.status_msg = "File selected. Press Start detection."

    def start(self):
        if not self.source_path:
            messagebox.showinfo("No file", "Please select a video or image first.")
            return
        if self.model is None:
            messagebox.showinfo("Please wait", "Model is still loading.")
            return
        if self.worker and self.worker.is_alive():
            return

        self.stop_event.clear()
        self.finished_msg = None
        self.stats = {"frame": 0, "total": 0, "current": 0, "max": 0, "fps": 0.0}
        self.progress["value"] = 0
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

        target = self.run_image if self.source_path.lower().endswith(IMAGE_EXT) else self.run_video
        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.status_msg = "Stopping..."

    def open_output(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.abspath(OUTPUT_DIR)
        try:
            if os.name == "nt":
                os.startfile(path)
            elif os.sys.platform == "darwin":
                os.system(f'open "{path}"')
            else:
                os.system(f'xdg-open "{path}"')
        except Exception:
            messagebox.showinfo("Output folder", path)

    # ---------- Worker threads ----------
    def run_image(self):
        try:
            self.status_msg = "Running detection on image..."
            frame = cv2.imread(self.source_path)
            if frame is None:
                raise ValueError("Could not read image.")
            result = self.model.predict(frame, imgsz=IMG_SIZE, conf=self.conf, verbose=False)[0]
            annotated = result.plot()
            count = len(result.boxes)

            if self.save_output.get():
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                name = os.path.splitext(os.path.basename(self.source_path))[0]
                out = os.path.join(OUTPUT_DIR, f"{name}_detected.jpg")
                cv2.imwrite(out, annotated)

            with self.lock:
                self.latest_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self.stats.update(frame=1, total=1, current=count, max=count)
            self.finished_msg = f"Done. {count} pothole(s) detected."
        except Exception as e:
            self.finished_msg = f"Error: {e}"

    def run_video(self):
        cap = None
        writer = None
        try:
            cap = cv2.VideoCapture(self.source_path)
            if not cap.isOpened():
                raise ValueError("Could not open video.")

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.stats["total"] = total

            if self.save_output.get():
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                name = os.path.splitext(os.path.basename(self.source_path))[0]
                out = os.path.join(OUTPUT_DIR, f"{name}_detected.mp4")
                writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

            self.status_msg = "Running detection..."
            frame_idx = 0
            max_count = 0
            last = time.time()

            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                result = self.model.predict(frame, imgsz=IMG_SIZE, conf=self.conf, verbose=False)[0]
                annotated = result.plot()
                count = len(result.boxes)
                max_count = max(max_count, count)

                if writer is not None:
                    writer.write(annotated)

                now = time.time()
                fps = 1.0 / max(now - last, 1e-6)
                last = now

                with self.lock:
                    self.latest_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    self.stats.update(frame=frame_idx, current=count, max=max_count, fps=fps)

            if self.stop_event.is_set():
                self.finished_msg = "Stopped."
            else:
                msg = "Done."
                if writer is not None:
                    msg += f" Saved to {os.path.abspath(OUTPUT_DIR)}"
                self.finished_msg = msg
        except Exception as e:
            self.finished_msg = f"Error: {e}"
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()

    # ---------- UI refresh ----------
    def poll(self):
        with self.lock:
            frame = self.latest_frame
            self.latest_frame = None
            s = dict(self.stats)

        if frame is not None:
            h, w = frame.shape[:2]
            scale = min(PREVIEW_W / w, PREVIEW_H / h)
            resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
            self.photo = ImageTk.PhotoImage(Image.fromarray(resized))
            self.preview.config(image=self.photo)

        if s["total"] > 0:
            self.progress["maximum"] = s["total"]
            self.progress["value"] = s["frame"]

        self.stats_label.config(
            text=f"Frame: {s['frame']}/{s['total'] or '?'}    "
                 f"Potholes in frame: {s['current']}    "
                 f"Max in a frame: {s['max']}    "
                 f"FPS: {s['fps']:.1f}")

        if self.model is not None and not (self.worker and self.worker.is_alive()):
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled")

        if self.finished_msg and not (self.worker and self.worker.is_alive()):
            self.status_msg = self.finished_msg
            self.finished_msg = None

        self.status_label.config(text=self.status_msg)
        self.root.after(30, self.poll)

    def on_close(self):
        self.stop_event.set()
        self.root.after(200, self.root.destroy)


if __name__ == "__main__":
    root = tk.Tk()
    PotholeApp(root)
    root.mainloop()