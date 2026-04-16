"""
AI Video Üretici — Sıfırdan Yeniden Yazıldı
Metin veya fotoğraftan gerçek MP4 video üretir.
Gereksinimler: pip install opencv-python pillow numpy
Opsiyonel ses: pip install moviepy
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os, sys, math, re, textwrap, threading, argparse
from pathlib import Path

try:
    from moviepy.editor import VideoFileClip, AudioFileClip
    from moviepy.audio.AudioClip import AudioArrayClip
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False

# ──────────────────────────────────────────────
# RENK PALETLERİ
# ──────────────────────────────────────────────
PALETTES = {
    "cosmic":     [(8,8,32),(60,0,120),(120,0,200),(200,100,255),(255,200,100)],
    "ocean":      [(0,20,60),(0,60,120),(0,120,180),(0,200,220),(200,240,255)],
    "fire":       [(20,0,0),(120,20,0),(200,80,0),(255,160,0),(255,240,100)],
    "forest":     [(0,20,0),(20,80,20),(60,140,60),(120,200,80),(200,240,160)],
    "neon":       [(10,0,20),(80,0,80),(160,0,200),(0,200,200),(200,255,0)],
    "monochrome": [(10,10,10),(50,50,50),(120,120,120),(200,200,200),(240,240,240)],
    "sunset":     [(20,0,40),(120,20,80),(200,60,80),(255,120,60),(255,220,100)],
    "aurora":     [(0,10,30),(0,80,80),(0,160,120),(80,220,160),(200,255,220)],
}

# ──────────────────────────────────────────────
# YARDIMCI
# ──────────────────────────────────────────────

def palette_gradient(palette, width, height, angle_deg=90, t=0.0):
    colors = np.array(palette, dtype=np.float32)
    n = len(colors) - 1
    angle = math.radians(angle_deg + t * 20)
    xs = np.linspace(0, 1, width)
    ys = np.linspace(0, 1, height)
    xx, yy = np.meshgrid(xs, ys)
    raw = (xx * math.cos(angle) + yy * math.sin(angle) + t * 0.3) % 1.0
    wave = np.sin(xx * 8 + t * 4) * 0.05 + np.sin(yy * 6 + t * 3) * 0.04
    val = np.clip(raw + wave, 0, 1)
    scaled = val * n
    idx = np.clip(scaled.astype(np.int32), 0, n - 1)
    frac = (scaled - idx)[..., np.newaxis]
    c1 = colors[idx]
    c2 = colors[np.clip(idx + 1, 0, n)]
    rgb = np.clip(c1 + (c2 - c1) * frac, 0, 255).astype(np.uint8)
    return rgb  # RGB H x W x 3

def get_font(size=32):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except:
                continue
    return ImageFont.load_default()

def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()] or [text.strip()]


# ──────────────────────────────────────────────
# SAHNE
# ──────────────────────────────────────────────

class Scene:
    def __init__(self, W, H, fps, palette_name, scene_type, text=""):
        self.W = W
        self.H = H
        self.fps = fps
        self.palette = PALETTES.get(palette_name, PALETTES["cosmic"])
        self.palette_name = palette_name
        self.scene_type = scene_type
        self.text = text

    def render_frame(self, t):
        if self.scene_type == "gradient_wave":
            frame = self._gradient_wave(t)
        elif self.scene_type == "particles":
            frame = self._particles(t)
        elif self.scene_type == "rings":
            frame = self._rings(t)
        elif self.scene_type == "grid":
            frame = self._grid(t)
        elif self.scene_type == "lines":
            frame = self._lines(t)
        else:
            frame = self._gradient_wave(t)

        fade = 1.0
        if t < 0.08:
            fade = t / 0.08
        elif t > 0.92:
            fade = (1.0 - t) / 0.08
        if fade < 1.0:
            frame = (frame * fade).astype(np.uint8)

        if self.text:
            frame = self._draw_subtitle(frame, t)
        return frame

    def _gradient_wave(self, t):
        rgb = palette_gradient(self.palette, self.W, self.H, angle_deg=45, t=t)
        xs = np.linspace(0, 2 * math.pi, self.W)
        ys = np.linspace(0, 2 * math.pi, self.H)
        xx, yy = np.meshgrid(xs, ys)
        glow = np.sin(xx + t * 5) * np.sin(yy + t * 3) * 0.12 + 0.88
        rgb = np.clip(rgb * glow[..., np.newaxis], 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _particles(self, t):
        rgb = palette_gradient(self.palette, self.W, self.H, angle_deg=0, t=t * 0.3)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cx, cy = self.W // 2, self.H // 2
        N = 300
        angles = np.linspace(0, 2 * math.pi, N)
        for i in range(N):
            speed = 80 + (i % 12) * 30
            radius = speed * t + math.sin(t * 6 + i * 0.4) * 20
            px = int(cx + math.cos(angles[i] + t * 0.8) * radius)
            py = int(cy + math.sin(angles[i] + t * 0.8) * radius)
            if 0 <= px < self.W and 0 <= py < self.H:
                ct = (i / N + t * 0.4) % 1.0
                ci = int(ct * (len(self.palette) - 1))
                c = self.palette[min(ci, len(self.palette) - 1)]
                size = max(1, int(5 * (1 - t * 0.6) + 1))
                cv2.circle(img, (px, py), size, (c[2], c[1], c[0]), -1)
        return img

    def _rings(self, t):
        rgb = palette_gradient(self.palette, self.W, self.H, angle_deg=270, t=t * 0.2)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cx, cy = self.W // 2, self.H // 2
        for i in range(14):
            r = int(40 + i * 50 + math.sin(t * 3 + i) * 18)
            thick = max(1, int(2 + math.sin(t * 4 + i * 0.5) * 2))
            ct = (i / 14 + t * 0.25) % 1.0
            ci = int(ct * (len(self.palette) - 1))
            c = self.palette[min(ci, len(self.palette) - 1)]
            rot = int((t * 40 + i * 12) % 360)
            arc = int(180 + 80 * math.sin(t * 2 + i))
            cv2.ellipse(img, (cx, cy), (r, int(r * 0.65)),
                        rot, 0, arc, (c[2], c[1], c[0]), thick)
        return img

    def _grid(self, t):
        img = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        gs = 50
        for gy in range(0, self.H, gs):
            for gx in range(0, self.W, gs):
                dist = math.sqrt((gx + gs // 2 - self.W / 2) ** 2 +
                                  (gy + gs // 2 - self.H / 2) ** 2)
                phase = dist / 220 - t * 2.5
                sz = int((gs // 2 - 2) * max(0, (0.5 + 0.5 * math.sin(phase))))
                ct = (dist / (self.W * 0.75) + t * 0.2) % 1.0
                ci = int(ct * (len(self.palette) - 1))
                c = self.palette[min(ci, len(self.palette) - 1)]
                cx2 = gx + gs // 2
                cy2 = gy + gs // 2
                if sz > 1:
                    cv2.rectangle(img,
                                  (cx2 - sz, cy2 - sz),
                                  (cx2 + sz, cy2 + sz),
                                  (c[2], c[1], c[0]), -1)
        return img

    def _lines(self, t):
        rgb = palette_gradient(self.palette, self.W, self.H, angle_deg=180, t=t * 0.15)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for i in range(28):
            pts = []
            for x in range(0, self.W, 6):
                base_y = self.H * (i + 1) / 29
                y = base_y + math.sin(x / 90 + t * 3 + i * 0.35) * 38 \
                           + math.sin(x / 35 + t * 5 + i * 0.6) * 14
                pts.append((x, int(y)))
            ct = (i / 28 + t * 0.12) % 1.0
            ci = int(ct * (len(self.palette) - 1))
            c = self.palette[min(ci, len(self.palette) - 1)]
            thick = max(1, int(1.5 + math.sin(t * 3 + i) * 1.2))
            for j in range(len(pts) - 1):
                cv2.line(img, pts[j], pts[j + 1], (c[2], c[1], c[0]), thick)
        return img

    def _draw_subtitle(self, bgr_img, t):
        pil = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        max_chars = max(30, self.W // 18)
        lines = []
        for para in self.text.split('\n'):
            wrapped = textwrap.wrap(para, width=max_chars) or ['']
            lines.extend(wrapped)
        fsize = max(22, min(52, self.W // 26))
        font = get_font(fsize)

        # Yazı tipografi efekti: t 0→0.6 arası karakter karakter açılır
        total_chars = sum(len(l) for l in lines)
        visible_chars = int(total_chars * min(1.0, t / 0.6))
        visible_lines = []
        remaining = visible_chars
        for line in lines:
            if remaining <= 0:
                break
            shown = line[:remaining]
            visible_lines.append(shown)
            remaining -= len(line)

        if not visible_lines:
            return bgr_img

        line_h = fsize + 10
        pad = 18
        total_h = line_h * len(visible_lines) + pad * 2
        max_w = 0
        for ln in visible_lines:
            try:
                bb = draw.textbbox((0, 0), ln, font=font)
                max_w = max(max_w, bb[2] - bb[0])
            except:
                max_w = max(max_w, len(ln) * fsize * 0.6)

        bx = max(10, (self.W - max_w) // 2 - pad)
        by = self.H - total_h - 30
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle([bx, by, bx + max_w + pad * 2, by + total_h],
                              radius=14, fill=(0, 0, 0, 175))
        pil = pil.convert("RGBA")
        pil = Image.alpha_composite(pil, overlay).convert("RGB")
        draw = ImageDraw.Draw(pil)
        for i, line in enumerate(visible_lines):
            try:
                bb = draw.textbbox((0, 0), line, font=font)
                lw = bb[2] - bb[0]
            except:
                lw = len(line) * fsize * 0.6
            lx = (self.W - lw) // 2
            ly = by + pad + i * line_h
            draw.text((lx + 2, ly + 2), line, font=font, fill=(0, 0, 0, 200))
            draw.text((lx, ly), line, font=font, fill=(255, 255, 245))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ──────────────────────────────────────────────
# FOTOGRAF SAHNESİ
# ──────────────────────────────────────────────

class PhotoScene:
    def __init__(self, W, H, fps, palette_name, source_bgr, text=""):
        self.W = W
        self.H = H
        self.fps = fps
        self.palette = PALETTES.get(palette_name, PALETTES["cosmic"])
        self.text = text
        self.src = source_bgr

    def render_frame(self, t):
        h, w = self.src.shape[:2]
        zoom = 1.0 + 0.25 * t
        pan_x = int(w * 0.06 * math.sin(t * math.pi))
        pan_y = int(h * 0.04 * math.sin(t * math.pi * 0.7 + 0.5))
        new_w = max(1, int(w / zoom))
        new_h = max(1, int(h / zoom))
        x1 = max(0, min(w - new_w, (w - new_w) // 2 + pan_x))
        y1 = max(0, min(h - new_h, (h - new_h) // 2 + pan_y))
        crop = self.src[y1:y1 + new_h, x1:x1 + new_w]
        frame = cv2.resize(crop, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

        # Renk tonu animasyonu
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + math.sin(t * math.pi) * 12) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.15 * math.sin(t * 2)), 0, 255)
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # t > 0.4'ten itibaren geometrik overlay
        overlay_t = max(0.0, (t - 0.4) / 0.6)
        if overlay_t > 0.01:
            ring_layer = np.zeros_like(frame)
            cx, cy = self.W // 2, self.H // 2
            for i in range(8):
                r = int(60 + i * 70 + math.sin(t * 3 + i) * 20)
                thick = max(1, int(2 + math.sin(t * 4 + i) * 1.5))
                ct = (i / 8 + t * 0.3) % 1.0
                ci = int(ct * (len(self.palette) - 1))
                c = self.palette[min(ci, len(self.palette) - 1)]
                arc = int(120 + 80 * math.sin(t * 2 + i))
                rot = int((t * 50 + i * 25) % 360)
                cv2.ellipse(ring_layer, (cx, cy), (r, int(r * 0.6)),
                            rot, 0, arc, (c[2], c[1], c[0]), thick)
            alpha = min(0.5, overlay_t * 0.5)
            frame = cv2.addWeighted(frame, 1.0 - alpha, ring_layer, alpha, 0)

        # Fade
        fade = 1.0
        if t < 0.06:
            fade = t / 0.06
        elif t > 0.94:
            fade = (1.0 - t) / 0.06
        if fade < 1.0:
            frame = (frame * fade).astype(np.uint8)

        if self.text:
            dummy = Scene(self.W, self.H, self.fps, "cosmic", "gradient_wave", self.text)
            frame = dummy._draw_subtitle(frame, t)

        return frame


# ──────────────────────────────────────────────
# ANA OLUŞTURUCU
# ──────────────────────────────────────────────

class VideoGenerator:

    def __init__(self, width=1280, height=720, fps=30):
        self.W = width
        self.H = height
        self.fps = fps

    def from_text(self, text, duration_sec, output_path,
                  palette_name="cosmic", with_music=False, music_path=None,
                  subtitle=True, progress_cb=None, log_cb=None):

        def log(m):
            print(m)
            if log_cb: log_cb(m)

        log(f"🎬 Metin → Video | {duration_sec}s | {self.W}x{self.H} | {self.fps}fps")

        sentences = split_sentences(text) if text.strip() else [""]
        secs_per_scene = max(4, min(10, duration_sec // max(1, len(sentences))))
        num_scenes = max(1, duration_sec // secs_per_scene)

        scene_texts = []
        for i in range(num_scenes):
            if subtitle and text.strip():
                idx = int(i * len(sentences) / num_scenes)
                scene_texts.append(sentences[min(idx, len(sentences) - 1)])
            else:
                scene_texts.append("")

        scene_types = self._choose_types(num_scenes, text)
        log(f"   {num_scenes} sahne: {scene_types}")

        total_frames = int(duration_sec * self.fps)
        frames_per_scene = total_frames // num_scenes

        temp = output_path.replace(".mp4", "_raw.mp4")
        writer = cv2.VideoWriter(temp, cv2.VideoWriter_fourcc(*'mp4v'),
                                 self.fps, (self.W, self.H))

        written = 0
        for si, (stype, stext) in enumerate(zip(scene_types, scene_texts)):
            sc_frames = frames_per_scene if si < num_scenes - 1 else (total_frames - written)
            log(f"   Sahne {si+1}/{num_scenes}: {stype!r} — \"{stext[:50]}\"")
            sc = Scene(self.W, self.H, self.fps, palette_name, stype, stext)
            for fi in range(sc_frames):
                t = fi / max(1, sc_frames - 1)
                frame = sc.render_frame(t)
                writer.write(frame)
                written += 1
                if progress_cb and fi % 8 == 0:
                    progress_cb(int(100 * written / total_frames))

        writer.release()
        log("   ✅ Kareler yazıldı")
        self._finalize(temp, output_path, duration_sec, with_music, music_path, palette_name, log)

    def from_image(self, image_path, duration_sec, output_path,
                   palette_name="cosmic", with_music=False, music_path=None,
                   text="", subtitle=True, progress_cb=None, log_cb=None):

        def log(m):
            print(m)
            if log_cb: log_cb(m)

        log(f"🖼️  Fotoğraf → Video | {image_path}")

        src = cv2.imread(image_path)
        if src is None:
            raise ValueError(f"Fotoğraf yüklenemedi: {image_path}")

        h, w = src.shape[:2]
        scale = min(self.W / w, self.H / h)
        nw, nh = int(w * scale), int(h * scale)
        canvas = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        y0 = (self.H - nh) // 2
        x0 = (self.W - nw) // 2
        canvas[y0:y0+nh, x0:x0+nw] = cv2.resize(src, (nw, nh))

        overlay_text = text if subtitle else ""
        total_frames = int(duration_sec * self.fps)

        temp = output_path.replace(".mp4", "_raw.mp4")
        writer = cv2.VideoWriter(temp, cv2.VideoWriter_fourcc(*'mp4v'),
                                 self.fps, (self.W, self.H))

        # Bölüm 1: Ken Burns (ilk %60)
        part1 = int(total_frames * 0.60)
        log(f"   Bölüm 1: Ken Burns animasyonu ({part1} kare)")
        photo_sc = PhotoScene(self.W, self.H, self.fps, palette_name, canvas, overlay_text)
        for fi in range(part1):
            t = fi / max(1, part1 - 1)
            writer.write(photo_sc.render_frame(t))
            if progress_cb and fi % 8 == 0:
                progress_cb(int(100 * fi / total_frames))

        # Bölüm 2: Efekt + fotoğraf karışımı (son %40)
        part2 = total_frames - part1
        log(f"   Bölüm 2: Efekt katmanı ({part2} kare)")
        eff_type = self._choose_types(1, text)[0]
        eff_scene = Scene(self.W, self.H, self.fps, palette_name, eff_type, overlay_text)
        photo_end = photo_sc.render_frame(1.0)
        for fi in range(part2):
            t = fi / max(1, part2 - 1)
            eff_frame = eff_scene.render_frame(t)
            blend = min(0.45, t * 0.45)
            merged = cv2.addWeighted(photo_end, 1.0 - blend, eff_frame, blend, 0)
            if overlay_text:
                merged = eff_scene._draw_subtitle(merged, t)
            if fi > part2 * 0.90:
                fade = 1.0 - (fi - part2 * 0.90) / (part2 * 0.10 + 1)
                merged = (merged * max(0, fade)).astype(np.uint8)
            writer.write(merged)
            if progress_cb and fi % 8 == 0:
                progress_cb(int(100 * (part1 + fi) / total_frames))

        writer.release()
        log("   ✅ Kareler yazıldı")
        self._finalize(temp, output_path, duration_sec, with_music, music_path, palette_name, log)

    def _choose_types(self, num_scenes, text=""):
        tl = text.lower()
        scores = {"gradient_wave": 1, "particles": 1, "rings": 1, "grid": 1, "lines": 1}
        kw = {
            "gradient_wave": ["evren","uzay","gece","yıldız","cosmos","derin","sonsuz","galaksi"],
            "particles":     ["enerji","patlama","ateş","güç","hız","parçacık","ışık","parlak"],
            "rings":         ["çember","halka","geometri","simetri","döngü","yuvarlak","spiral"],
            "grid":          ["kod","dijital","teknoloji","matris","piksel","veri","sistem","ağ"],
            "lines":         ["deniz","su","akış","dalgalar","nehir","dans","müzik","ritim","rüzgar"],
        }
        for stype, words in kw.items():
            for w in words:
                if w in tl:
                    scores[stype] += 3
        ranked = sorted(scores, key=lambda k: -scores[k])
        return [ranked[i % len(ranked)] for i in range(num_scenes)]

    def _finalize(self, temp, output, duration_sec, with_music, music_path, palette_name, log):
        if with_music and MOVIEPY_AVAILABLE:
            log("   🎵 Ses ekleniyor...")
            try:
                vid = VideoFileClip(temp)
                sr = 44100
                if music_path and os.path.exists(music_path):
                    aud = AudioFileClip(music_path).subclip(0, duration_sec)
                else:
                    aud_arr = self._gen_audio(duration_sec, sr, palette_name)
                    aud = AudioArrayClip(aud_arr, fps=sr)
                vid.set_audio(aud).write_videofile(output, codec='libx264',
                                                   audio_codec='aac',
                                                   verbose=False, logger=None)
                vid.close()
                os.remove(temp)
                log(f"   ✅ Ses eklendi: {output}")
                return
            except Exception as e:
                log(f"   ⚠️  Ses eklenemedi ({e}), müziksiz devam...")

        try:
            import subprocess
            r = subprocess.run(
                ["ffmpeg", "-y", "-i", temp,
                 "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", output],
                capture_output=True)
            if r.returncode == 0:
                os.remove(temp)
                log(f"   ✅ Video kaydedildi: {output}")
            else:
                os.rename(temp, output)
                log(f"   ✅ Video kaydedildi (ham): {output}")
        except FileNotFoundError:
            os.rename(temp, output)
            log(f"   ✅ Video kaydedildi (ffmpeg yok): {output}")

    def _gen_audio(self, dur, sr, palette_name):
        base = {"cosmic":[55,110,165],"ocean":[60,90,180],"fire":[80,160,320],
                "forest":[65,130,260],"neon":[70,210,420],"monochrome":[50,100,200],
                "sunset":[58,116,232],"aurora":[62,124,248]}
        freqs = base.get(palette_name, [55, 110, 165])
        t = np.linspace(0, dur, int(sr * dur))
        audio = np.zeros_like(t)
        for i, f in enumerate(freqs):
            audio += (0.2 / (i + 1)) * np.sin(2 * math.pi * f * t)
        fade = int(sr * 1.5)
        audio[:fade] *= np.linspace(0, 1, fade)
        audio[-fade:] *= np.linspace(1, 0, fade)
        audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.7
        return np.column_stack([audio, audio]).astype(np.float32)


# ──────────────────────────────────────────────
# GUI
# ──────────────────────────────────────────────

def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    BG, CARD, BORDER = "#080810", "#0e0e1a", "#1e1e35"
    FG, FG_M = "#e8e4ff", "#6b6b9a"
    ACCENT = "#7c3aed"
    ACCENT2 = "#c084fc"
    GREEN = "#34d399"
    FH = ("Segoe UI", 11, "bold")
    FN = ("Segoe UI", 10)
    FS = ("Segoe UI", 9)
    FM = ("Courier New", 9)

    root = tk.Tk()
    root.title("AI Video Üretici")
    root.configure(bg=BG)
    root.geometry("720x860")

    outer = tk.Frame(root, bg=BG)
    outer.pack(fill="both", expand=True)
    cw = tk.Canvas(outer, bg=BG, highlightthickness=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=cw.yview)
    cw.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    cw.pack(side="left", fill="both", expand=True)
    mf = tk.Frame(cw, bg=BG)
    cw.create_window((0, 0), window=mf, anchor="nw")
    mf.bind("<Configure>", lambda e: cw.configure(scrollregion=cw.bbox("all")))

    def card(parent):
        f = tk.Frame(parent, bg=CARD, padx=16, pady=12,
                     highlightthickness=1, highlightbackground=BORDER)
        f.pack(fill="x", padx=16, pady=6)
        return f

    def section(parent, t):
        tk.Label(parent, text=t, bg=CARD, fg=ACCENT2, font=FH).pack(anchor="w", pady=(0, 6))

    def lbl(p, t):
        tk.Label(p, text=t, bg=CARD, fg=FG_M, font=FS).pack(side="left", padx=(0, 4))

    # Metin
    c1 = card(mf); section(c1, "📝  Metin / Prompt")
    tk.Label(c1, text="Her cümle ayrı bir sahne oluşturur. Ne kadar detaylı yazarsan o kadar iyi:",
             bg=CARD, fg=FG_M, font=FS, wraplength=620, justify="left").pack(anchor="w")
    text_box = tk.Text(c1, height=7, bg="#07070f", fg=FG, relief="flat",
                       insertbackground=ACCENT2, font=FN,
                       highlightthickness=1, highlightbackground=BORDER)
    text_box.pack(fill="x", pady=(4, 0))

    # Fotoğraf
    c2 = card(mf); section(c2, "🖼️   Fotoğraf (opsiyonel)")
    image_path_var = tk.StringVar()
    ir = tk.Frame(c2, bg=CARD); ir.pack(fill="x")
    tk.Entry(ir, textvariable=image_path_var, bg="#07070f", fg=FG, relief="flat",
             font=FN, highlightthickness=1, highlightbackground=BORDER,
             insertbackground=ACCENT2).pack(side="left", fill="x", expand=True, padx=(0, 8))
    tk.Button(ir, text="Seç", bg=CARD, fg=FG_M, relief="flat", font=FS, cursor="hand2",
              command=lambda: image_path_var.set(
                  filedialog.askopenfilename(
                      filetypes=[("Görsel", "*.jpg *.jpeg *.png *.bmp *.webp")])
              )).pack(side="right")

    # Ayarlar
    c3 = card(mf); section(c3, "⚙️   Ayarlar")
    ra = tk.Frame(c3, bg=CARD); ra.pack(fill="x", pady=2)
    rb = tk.Frame(c3, bg=CARD); rb.pack(fill="x", pady=2)

    lbl(ra, "Süre (sn):")
    duration_var = tk.IntVar(value=30)
    tk.Spinbox(ra, from_=5, to=300, textvariable=duration_var, width=5,
               bg="#07070f", fg=FG, relief="flat", font=FN,
               buttonbackground=CARD).pack(side="left", padx=(0, 16))
    lbl(ra, "FPS:")
    fps_var = tk.IntVar(value=30)
    ttk.Combobox(ra, textvariable=fps_var, values=[15, 24, 30, 60],
                 width=4, state="readonly").pack(side="left", padx=(0, 16))
    lbl(ra, "Çözünürlük:")
    res_var = tk.StringVar(value="1280x720")
    ttk.Combobox(ra, textvariable=res_var,
                 values=["640x360", "854x480", "1280x720", "1920x1080"],
                 width=10, state="readonly").pack(side="left")

    lbl(rb, "Palet:")
    palette_var = tk.StringVar(value="cosmic")
    ttk.Combobox(rb, textvariable=palette_var, values=list(PALETTES.keys()),
                 width=12, state="readonly").pack(side="left", padx=(0, 16))
    subtitle_var = tk.BooleanVar(value=True)
    tk.Checkbutton(rb, text="Altyazı göster", variable=subtitle_var,
                   bg=CARD, fg=FG, selectcolor=CARD, activebackground=CARD,
                   font=FN).pack(side="left", padx=(0, 16))
    music_var = tk.BooleanVar(value=False)
    tk.Checkbutton(rb, text="Ambient müzik", variable=music_var,
                   bg=CARD, fg=FG, selectcolor=CARD, activebackground=CARD,
                   font=FN).pack(side="left")

    # Müzik
    c4 = card(mf); section(c4, "🎵   Müzik dosyası (opsiyonel)")
    music_path_var = tk.StringVar()
    mr = tk.Frame(c4, bg=CARD); mr.pack(fill="x")
    tk.Entry(mr, textvariable=music_path_var, bg="#07070f", fg=FG, relief="flat",
             font=FN, highlightthickness=1, highlightbackground=BORDER,
             insertbackground=ACCENT2).pack(side="left", fill="x", expand=True, padx=(0, 8))
    tk.Button(mr, text="Seç", bg=CARD, fg=FG_M, relief="flat", font=FS, cursor="hand2",
              command=lambda: music_path_var.set(
                  filedialog.askopenfilename(filetypes=[("Ses", "*.mp3 *.wav *.ogg")])
              )).pack(side="right")

    # Çıktı
    c5 = card(mf); section(c5, "💾   Kayıt yeri")
    output_var = tk.StringVar(value="cikti_video.mp4")
    or_ = tk.Frame(c5, bg=CARD); or_.pack(fill="x")
    tk.Entry(or_, textvariable=output_var, bg="#07070f", fg=FG, relief="flat",
             font=FN, highlightthickness=1, highlightbackground=BORDER,
             insertbackground=ACCENT2).pack(side="left", fill="x", expand=True, padx=(0, 8))
    tk.Button(or_, text="Seç", bg=CARD, fg=FG_M, relief="flat", font=FS, cursor="hand2",
              command=lambda: output_var.set(
                  filedialog.asksaveasfilename(defaultextension=".mp4",
                                              filetypes=[("MP4", "*.mp4")])
              )).pack(side="right")

    # İlerleme
    c6 = card(mf); section(c6, "📊   İlerleme")
    progress_var = tk.DoubleVar()
    style = ttk.Style(); style.theme_use("default")
    style.configure("D.Horizontal.TProgressbar",
                    troughcolor="#1e1e35", background=ACCENT, borderwidth=0)
    ttk.Progressbar(c6, variable=progress_var, maximum=100,
                    style="D.Horizontal.TProgressbar").pack(fill="x", pady=(0, 8))
    log_box = tk.Text(c6, height=9, bg="#04040a", fg=GREEN, relief="flat", bd=0,
                      font=FM, highlightthickness=1, highlightbackground=BORDER,
                      state="disabled")
    log_box.pack(fill="x")

    def log_msg(m):
        log_box.configure(state="normal")
        log_box.insert("end", m + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")
        root.update_idletasks()

    def set_progress(p):
        progress_var.set(p)
        root.update_idletasks()

    # Buton
    bf = tk.Frame(mf, bg=BG); bf.pack(fill="x", padx=16, pady=(8, 20))
    gen_btn = tk.Button(bf, text="▶  Video Üret", bg=ACCENT, fg="white",
                        font=("Segoe UI", 11, "bold"), relief="flat", bd=0,
                        pady=12, cursor="hand2", activebackground="#5b21b6",
                        activeforeground="white")
    gen_btn.pack(fill="x")

    def start():
        txt = text_box.get("1.0", "end").strip()
        img = image_path_var.get().strip()
        if not txt and not img:
            messagebox.showwarning("Uyarı", "Metin yazın veya fotoğraf seçin.")
            return
        out = output_var.get().strip()
        if not out:
            messagebox.showwarning("Uyarı", "Çıktı dosyası belirtin.")
            return
        try:
            w_s, h_s = res_var.get().split("x")
            W, H = int(w_s), int(h_s)
        except:
            W, H = 1280, 720

        gen_btn.configure(state="disabled", text="⏳  Üretiliyor...")
        progress_var.set(0)
        log_box.configure(state="normal"); log_box.delete("1.0", "end"); log_box.configure(state="disabled")

        def run():
            try:
                g = VideoGenerator(W, H, fps_var.get())
                mp = music_path_var.get().strip() or None
                if img:
                    g.from_image(img, duration_var.get(), out,
                                 palette_var.get(), music_var.get(), mp,
                                 txt, subtitle_var.get(), set_progress, log_msg)
                else:
                    g.from_text(txt, duration_var.get(), out,
                                palette_var.get(), music_var.get(), mp,
                                subtitle_var.get(), set_progress, log_msg)
                progress_var.set(100)
                log_msg(f"\n🎉 Tamamlandı → {out}")
                messagebox.showinfo("Tamamlandı", f"Video kaydedildi:\n{out}")
            except Exception as e:
                import traceback
                log_msg(f"\n❌ Hata: {e}\n{traceback.format_exc()}")
                messagebox.showerror("Hata", str(e))
            finally:
                gen_btn.configure(state="normal", text="▶  Video Üret")

        threading.Thread(target=run, daemon=True).start()

    gen_btn.configure(command=start)
    root.mainloop()


# ──────────────────────────────────────────────
# KOMUT SATIRI
# ──────────────────────────────────────────────

def main():
    if len(sys.argv) == 1:
        run_gui()
        return

    p = argparse.ArgumentParser(description="🎬 AI Video Üretici",
        epilog="""
Örnekler:
  python generetor.py                                         # GUI
  python generetor.py --text "Merhaba dünya!" --output v.mp4
  python generetor.py --image foto.jpg --text "Açıklama" --output v.mp4 --palette fire
        """)
    p.add_argument("--text",        type=str, default="")
    p.add_argument("--image",       type=str, default="")
    p.add_argument("--duration",    type=int, default=30)
    p.add_argument("--output",      type=str, default="output.mp4")
    p.add_argument("--palette",     type=str, default="cosmic", choices=list(PALETTES.keys()))
    p.add_argument("--width",       type=int, default=1280)
    p.add_argument("--height",      type=int, default=720)
    p.add_argument("--fps",         type=int, default=30)
    p.add_argument("--music",       action="store_true")
    p.add_argument("--music-file",  type=str, default="")
    p.add_argument("--no-subtitle", action="store_true")
    args = p.parse_args()

    if not args.text and not args.image:
        p.error("--text veya --image gerekli.")

    g = VideoGenerator(args.width, args.height, args.fps)
    mp = args.music_file or None
    if args.image:
        if not os.path.exists(args.image):
            print(f"❌ Dosya bulunamadı: {args.image}"); sys.exit(1)
        g.from_image(args.image, args.duration, args.output,
                     args.palette, args.music, mp,
                     args.text, not args.no_subtitle)
    else:
        g.from_text(args.text, args.duration, args.output,
                    args.palette, args.music, mp,
                    not args.no_subtitle)
    print(f"\n🎉 Tamamlandı! → {args.output}")


if __name__ == "__main__":
    main()