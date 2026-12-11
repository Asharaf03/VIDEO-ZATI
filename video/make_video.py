#!/usr/bin/env python3
"""Build a vertical (1080x1920) narrated, animated video from script_data.py.

Steps: TTS per sentence (Piper) -> timeline -> frames (Pillow) -> MP4 (ffmpeg).
Usage: python3 make_video.py [--preview SECONDS]
"""
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tarfile
import urllib.request
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from script_data import PRESENTER, ROLE, SLIDES

W, H, FPS = 1080, 1920, 30
ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(ROOT, "build")
OUT = os.path.join(ROOT, "output")
PHOTO = os.path.join(ROOT, "assets", "izzati.jpg")
VOICE_URL = "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-en-us-lessac-medium.tar.gz"
MODEL = os.path.join(BUILD, "voice", "en-us-lessac-medium.onnx")

FONT_DIR = "/usr/share/fonts/opentype/inter/"
EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"

LEAD_IN, GAP, SLIDE_GAP, TAIL = 0.8, 0.45, 1.0, 1.6
FADE = 0.3

# Palette
ACCENT = (94, 234, 212)      # teal
ACCENT2 = (251, 191, 36)     # amber
TEXT = (255, 255, 255)
MUTED = (203, 213, 225)

# Layout
PANEL = (60, 730, 1020, 1470)
PAD = 52
INNER_X = PANEL[0] + PAD
INNER_W = PANEL[2] - PANEL[0] - 2 * PAD
PHOTO_CY, PHOTO_D = 365, 400
FACE_DIR = os.path.join(BUILD, "face_frames")  # talking-head frames (25 fps), optional
FACE_FPS = 25
SUB_CY = 1635


def font(weight, size):
    return ImageFont.truetype(f"{FONT_DIR}Inter-{weight}.otf", int(size))


# ---------------------------------------------------------------- audio

def ensure_voice():
    if os.path.exists(MODEL):
        return
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    tgz = os.path.join(BUILD, "voice.tar.gz")
    urllib.request.urlretrieve(VOICE_URL, tgz)
    with tarfile.open(tgz) as tf:
        tf.extractall(os.path.dirname(MODEL))


def tts(text, path):
    if os.path.exists(path) and os.path.exists(path + ".txt") and open(path + ".txt").read() == text:
        return
    subprocess.run(["piper", "-m", MODEL, "-f", path], input=text.encode(), check=True,
                   capture_output=True)
    open(path + ".txt", "w").write(text)


def read_wav(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return sr, data


def build_audio():
    """Synthesize every sentence and return (timeline, audio, sample_rate)."""
    ensure_voice()
    os.makedirs(os.path.join(BUILD, "tts"), exist_ok=True)
    timeline, chunks = [], []
    sr = None
    t = LEAD_IN
    for si, slide in enumerate(SLIDES):
        if si > 0:
            t += SLIDE_GAP - GAP
        for ji, s in enumerate(slide["sentences"]):
            path = os.path.join(BUILD, "tts", f"s{si}_{ji}.wav")
            tts(s.get("tts", s["text"]), path)
            sr, data = read_wav(path)
            # trim leading/trailing near-silence for tighter sync
            nz = np.nonzero(np.abs(data) > 300)[0]
            if len(nz):
                data = data[max(0, nz[0] - int(0.03 * sr)): nz[-1] + int(0.08 * sr)]
            dur = len(data) / sr
            timeline.append(dict(s, slide=si, start=t, end=t + dur))
            chunks.append((t, data))
            t += dur + GAP
    total = t - GAP + TAIL
    audio = np.zeros(int(total * sr) + sr, dtype=np.int16)
    for start, data in chunks:
        i = int(start * sr)
        audio[i:i + len(data)] = data
    audio = audio[:int(total * sr)]
    return timeline, audio, sr, total


def write_wav(path, audio, sr):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(audio.tobytes())


def mouth_levels(audio, sr, n_frames):
    """Fast-reacting 0..1 mouth opening per frame (closes between syllables)."""
    hop = sr / FPS
    a = audio.astype(np.float32) / 32768
    lv = np.array([math.sqrt(float(np.mean(a[int(f * hop): int((f + 1) * hop)] ** 2) or 0))
                   for f in range(n_frames)])
    ref = np.percentile(lv[lv > 0.01], 85) if np.any(lv > 0.01) else 1
    lv = np.clip((lv - 0.012) / (ref - 0.012), 0, 1) ** 0.8
    out = np.zeros_like(lv)
    for f in range(n_frames):
        prev = out[f - 1] if f else 0
        out[f] = prev + (lv[f] - prev) * (0.75 if lv[f] > prev else 0.45)
    return out


def voice_levels(audio, sr, n_frames):
    """Smoothed 0..1 loudness per video frame (drives the speaking ring)."""
    hop = sr / FPS
    lv = np.zeros(n_frames)
    a = audio.astype(np.float32) / 32768
    for f in range(n_frames):
        seg = a[int(f * hop): int((f + 1) * hop)]
        lv[f] = math.sqrt(float(np.mean(seg ** 2))) if len(seg) else 0
    lv = np.clip(lv / (np.percentile(lv[lv > 0.005], 90) + 1e-6), 0, 1) if np.any(lv > 0.005) else lv
    out = np.zeros_like(lv)
    for f in range(n_frames):  # fast attack, slow release
        prev = out[f - 1] if f else 0
        out[f] = prev + (lv[f] - prev) * (0.6 if lv[f] > prev else 0.15)
    return out


# ---------------------------------------------------------------- drawing helpers

def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def wrap(text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if fnt.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_sprite(lines, fnt, color, line_h, align="left", width=None, shadow=False):
    asc, desc = fnt.getmetrics()
    w = width or int(max(fnt.getlength(l) for l in lines)) + 4
    h = int(line_h * (len(lines) - 1) + asc + desc) + 4
    im = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = 4 + ((w - fnt.getlength(l)) / 2 if align == "center" else 0)
        y = 4 + i * line_h
        if shadow:
            d.text((x + 2, y + 3), l, font=fnt, fill=(0, 0, 0, 140))
        d.text((x, y), l, font=fnt, fill=color)
    return im


def spaced_text_sprite(text, fnt, color, spacing):
    w = int(sum(fnt.getlength(c) + spacing for c in text)) + 8
    asc, desc = fnt.getmetrics()
    im = Image.new("RGBA", (w, asc + desc + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = 4
    for c in text:
        d.text((x, 4), c, font=fnt, fill=color)
        x += fnt.getlength(c) + spacing
    return im


_EMOJI_CACHE = {}


def emoji_sprite(ch, size):
    key = (ch, size)
    if key not in _EMOJI_CACHE:
        ef = ImageFont.truetype(EMOJI_FONT, 109)
        im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((10, 10), ch, font=ef, embedded_color=True)
        im = im.crop(im.getbbox())
        s = size / max(im.size)
        _EMOJI_CACHE[key] = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))),
                                      Image.LANCZOS)
    return _EMOJI_CACHE[key]


def rounded(size, radius, fill, outline=None, width=0):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=fill,
                                         outline=outline, width=width)
    return im


def with_alpha(sprite, alpha):
    if alpha >= 0.999:
        return sprite
    s = sprite.copy()
    s.putalpha(s.getchannel("A").point(lambda v: int(v * alpha)))
    return s


def paste(canvas, sprite, x, y, alpha=1.0):
    if alpha <= 0.003:
        return
    canvas.alpha_composite(with_alpha(sprite, alpha), (int(round(x)), int(round(y))))


# ---------------------------------------------------------------- static layers

def make_background():
    top, bot = np.array([11, 17, 38]), np.array([17, 52, 66])
    g = np.linspace(0, 1, H)[:, None]
    col = (top * (1 - g) + bot * g).astype(np.uint8)
    arr = np.repeat(col[:, None, :], W, axis=1).reshape(H, W, 3)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def make_blob(color, size, alpha):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse((size * 0.2, size * 0.2, size * 0.8, size * 0.8), fill=color + (alpha,))
    return im.filter(ImageFilter.GaussianBlur(size * 0.12))


def make_photo(im=None):
    im = im or Image.open(PHOTO).convert("RGB")
    cx, cy, side = 545, 585, 760  # face-centred square crop
    im = im.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))
    big = PHOTO_D * 2
    im = im.resize((big, big), Image.LANCZOS)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    out = im.convert("RGBA")
    out.putalpha(mask)
    return out


# ---------------------------------------------------------------- scene layout

def split_subtitles(s):
    """Break a sentence into short subtitle chunks timed by character count."""
    words = s["text"].split()
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if (w[-1] in ".,:;" and len(cur) >= 5) or len(cur) >= 11:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if chunks and len(cur) <= 2:
            chunks[-1] += " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    total_chars = sum(len(c) + 1 for c in chunks)
    t, dur, out = s["start"], s["end"] - s["start"], []
    for c in chunks:
        d = dur * (len(c) + 1) / total_chars
        out.append((c, t, t + d))
        t += d
    return out


def cue_time(s, word):
    text = s["text"].lower()
    i = text.find(word.lower())
    if i < 0:
        return None
    return s["start"] + (s["end"] - s["start"]) * i / len(text) - 0.1


def layout_scene(sentences, scale=1.0):
    """Build sprites + positions for one scene; returns list of elements."""
    first = sentences[0]
    kfont = font("SemiBold", 28)
    tfont = font("ExtraBold", 62 * min(1, scale + 0.1))
    sfont = font("Regular", 35 * min(1, scale + 0.05))
    lfont = font("SemiBold", 40 * scale)
    dfont = font("Regular", 31 * scale)
    tile = int(96 * scale)

    els = []
    y = PANEL[1] + PAD - 6
    kick = spaced_text_sprite(first["kicker"], kfont, ACCENT + (255,), 3)
    els.append(dict(key="kicker", sprite=kick, x=INNER_X - 4, y=y))
    bar = rounded((60, 6), 3, ACCENT2 + (255,))
    els.append(dict(key="bar", sprite=bar, x=INNER_X, y=y + 48))
    y += 74
    tl = wrap(first["title"], tfont, INNER_W)
    lh = tfont.size * 1.12
    els.append(dict(key="title", sprite=text_sprite(tl, tfont, TEXT, lh), x=INNER_X - 4, y=y))
    y += lh * len(tl) + 14

    # subtitle: use the first one in the scene that is set (keeps layout stable)
    subs = [s.get("subtitle") for s in sentences if s.get("subtitle")]
    sub_by_sentence = {}
    if subs:
        for s in sentences:
            if s.get("subtitle"):
                sub_by_sentence.setdefault(s["subtitle"], s)
        sub_y = y
        max_lines = 0
        for text, s in sub_by_sentence.items():
            sl = wrap(text, sfont, INNER_W)
            max_lines = max(max_lines, len(sl))
            els.append(dict(key="sub:" + text, sprite=text_sprite(sl, sfont, MUTED, sfont.size * 1.35),
                            x=INNER_X - 4, y=sub_y, sentence=s))
        y += sfont.size * 1.35 * max_lines + 10
    y += 26

    area_top, area_bot = y, PANEL[3] - PAD

    # items: union over the scene, in order of first appearance
    items = {}
    for s in sentences:
        for it in s.get("items", []):
            emo, label, desc = it[0], it[1], it[2]
            cue = it[3] if len(it) > 3 else label.split()[0]
            if label not in items:
                items[label] = dict(emoji=emo, label=label, desc="", cue=cue, sentence=s)
            if desc and not items[label]["desc"]:
                items[label]["desc"] = desc
                items[label]["desc_sentence"] = s

    rows = []
    for it in items.values():
        ll = wrap(it["label"], lfont, INNER_W - tile - 28)
        lab = text_sprite(ll, lfont, TEXT, lfont.size * 1.18)
        dsp = None
        if it["desc"]:
            dl = wrap(it["desc"], dfont, INNER_W - tile - 28)
            dsp = text_sprite(dl, dfont, MUTED, dfont.size * 1.3)
        text_h = lab.height - 8 + (dsp.height + 2 if dsp else 0)
        rows.append((it, lab, dsp, max(tile, text_h)))
    gap = 24 * scale
    total_h = sum(r[3] for r in rows) + gap * max(0, len(rows) - 1)
    if rows and total_h > area_bot - area_top and scale > 0.6:
        return layout_scene(sentences, scale - 0.08)

    y = area_top
    for it, lab, dsp, rh in rows:
        t_sprite = rounded((tile, tile), int(tile * 0.28), (255, 255, 255, 24),
                           outline=(255, 255, 255, 40), width=2)
        em = emoji_sprite(it["emoji"], int(tile * 0.6))
        t_sprite.alpha_composite(em, ((tile - em.width) // 2, (tile - em.height) // 2))
        text_h = lab.height - 8 + (dsp.height + 2 if dsp else 0)
        ty = y + (rh - text_h) / 2 - 4
        els.append(dict(key="tile:" + it["label"], sprite=t_sprite, x=INNER_X, y=y + (rh - tile) / 2,
                        item=it, kind="tile"))
        els.append(dict(key="label:" + it["label"], sprite=lab, x=INNER_X + tile + 24, y=ty,
                        item=it, kind="label"))
        if dsp:
            els.append(dict(key="desc:" + it["label"], sprite=dsp, x=INNER_X + tile + 26,
                            y=ty + lab.height - 6, item=it, kind="desc"))
        y += rh + gap

    # hero emoji (only while no items are on screen)
    hero_s = [s for s in sentences if s.get("hero")]
    if hero_s:
        hs = emoji_sprite(hero_s[0]["hero"], 230)
        glow = make_blob(ACCENT, 520, 70)
        cy = (area_top + area_bot) / 2
        els.append(dict(key="heroglow", sprite=glow, x=W / 2 - 260, y=cy - 260, kind="hero"))
        els.append(dict(key="hero", sprite=hs, x=W / 2 - hs.width / 2, y=cy - hs.height / 2, kind="hero"))
    return els


def build_scenes(timeline):
    """Group consecutive sentences into scenes and assign in/out times."""
    groups = []
    for s in timeline:
        key = (s["slide"], s["kicker"], s["title"])
        if groups and groups[-1][0] == key:
            groups[-1][1].append(s)
        else:
            groups.append((key, [s]))

    elements = []
    for gi, (_, sents) in enumerate(groups):
        t_in = 0.35 if gi == 0 else sents[0]["start"] - 0.05
        t_out = groups[gi + 1][1][0]["start"] - 0.35 if gi + 1 < len(groups) else 1e9
        hero_out = 1e9
        for s in sents:
            if not s.get("hero"):
                hero_out = s["start"] - 0.35 if s is not sents[0] else -1
                break
        for e in layout_scene(sents):
            k, start, end, stagger = e["key"], t_in, t_out, 0
            order = ["kicker", "bar", "title"]
            if k in order:
                stagger = 0.08 * order.index(k)
            elif k.startswith("sub:"):
                start = max(t_in + 0.16, e["sentence"]["start"] - 0.05)
                later = [s for s in sents if s["start"] > e["sentence"]["start"]
                         and s.get("subtitle") and s["subtitle"] != k[4:]]
                if later:
                    end = later[0]["start"] - 0.35
            elif e.get("kind") == "hero":
                stagger = 0.22
                end = min(end, hero_out)
                if hero_out < 0:
                    continue
            elif e.get("kind") in ("tile", "label"):
                it = e["item"]
                s = it["sentence"]
                cue = cue_time(s, it["cue"])
                start = max(t_in + 0.2, s["start"] - 0.05, cue if cue else 0)
                if hero_out < 1e9 and s["start"] >= hero_out:
                    start = max(start, hero_out + FADE)
                if e["kind"] == "label":
                    stagger = 0.06
            elif e.get("kind") == "desc":
                it = e["item"]
                ds = it["desc_sentence"]
                cue = cue_time(ds, it["cue"]) if ds is not it["sentence"] else None
                start = max(t_in + 0.3, ds["start"], cue + 0.25 if cue else 0)
                if ds is it["sentence"]:
                    c0 = cue_time(ds, it["cue"])
                    start = max(start, (c0 or 0) + 0.15)
            e["t_in"], e["t_out"] = start + stagger, end
            elements.append(e)
    return elements


def build_slide_pills(timeline):
    fnt = font("SemiBold", 27)
    pills = []
    for si, slide in enumerate(SLIDES):
        sents = [s for s in timeline if s["slide"] == si]
        txt = spaced_text_sprite(slide["label"], fnt, TEXT + (255,), 2)
        pw, ph = txt.width + 48, 62
        pill = rounded((pw, ph), ph // 2, (255, 255, 255, 30), outline=ACCENT + (150,), width=2)
        pill.alpha_composite(txt, (24, (ph - txt.height) // 2 + 1))
        nxt = [s for s in timeline if s["slide"] == si + 1]
        pills.append(dict(sprite=pill, x=(W - pw) / 2, y=44,
                          t_in=0.2 if si == 0 else sents[0]["start"] - 0.05,
                          t_out=nxt[0]["start"] - 0.35 if nxt else 1e9))
    return pills


def build_subtitles(timeline):
    fnt = font("Bold", 46)
    subs = []
    for s in timeline:
        for text, a, b in split_subtitles(s):
            lines = wrap(text, fnt, 900)
            sp = text_sprite(lines, fnt, TEXT, 60, align="center", width=920, shadow=True)
            box = rounded((sp.width + 40, sp.height + 28), 26, (0, 0, 0, 120))
            box.alpha_composite(sp, (20, 12))
            subs.append(dict(sprite=box, x=(W - box.width) / 2, y=SUB_CY - box.height / 2,
                             t_in=a, t_out=b))
    return subs


# ---------------------------------------------------------------- renderer

class Renderer:
    def __init__(self, timeline, levels, total, mouth):
        self.total = total
        self.levels = levels
        self.mouth = mouth
        self.bg = make_background()
        self.blobs = [(make_blob(ACCENT, 900, 60), 0.0), (make_blob((139, 92, 246), 1000, 55), 2.1),
                      (make_blob(ACCENT2, 800, 35), 4.2)]
        self.photo = make_photo()
        from mouth import open_mouth
        src = Image.open(PHOTO).convert("RGB")
        self.mouth_imgs = [make_photo(open_mouth(src, q / 12)) for q in range(13)]
        self.face_frames = sorted(os.listdir(FACE_DIR)) if os.path.isdir(FACE_DIR) else []
        big = PHOTO_D * 2
        self.face_mask = Image.new("L", (big, big), 0)
        ImageDraw.Draw(self.face_mask).ellipse((0, 0, big - 1, big - 1), fill=255)
        self.panel = rounded((PANEL[2] - PANEL[0], PANEL[3] - PANEL[1]), 44, (255, 255, 255, 18),
                             outline=(255, 255, 255, 38), width=2)
        self.name = text_sprite([PRESENTER], font("Bold", 54), TEXT, 60, shadow=True)
        self.role = spaced_text_sprite(ROLE.upper(), font("SemiBold", 28), ACCENT + (255,), 4)
        self.elements = build_scenes(timeline)
        self.pills = build_slide_pills(timeline)
        self.subs = build_subtitles(timeline)
        self.ring_cache = {}
        self.track = rounded((W - 160, 6), 3, (255, 255, 255, 40))

    def fade_alpha(self, t, t_in, t_out, dur=FADE):
        if t < t_in or t > t_out + dur:
            return 0.0, 1.0
        a_in = ease_out((t - t_in) / dur)
        a_out = 1 - ease_out((t - t_out) / dur) if t > t_out else 1.0
        return min(a_in, a_out), a_in

    def ring(self, level):
        q = round(level * 20)
        if q not in self.ring_cache:
            lv = q / 20
            size = PHOTO_D + 120
            im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            c = size / 2
            r = PHOTO_D / 2 + 14 + 22 * lv
            d.ellipse((c - r, c - r, c + r, c + r), outline=ACCENT + (int(60 + 140 * lv),), width=6)
            r2 = PHOTO_D / 2 + 7
            d.ellipse((c - r2, c - r2, c + r2, c + r2), outline=ACCENT + (255,), width=6)
            self.ring_cache[q] = im
        return self.ring_cache[q]

    def frame(self, f):
        t = f / FPS
        img = self.bg.copy()
        for i, (blob, ph) in enumerate(self.blobs):
            x = W * (0.2 + 0.6 * (0.5 + 0.5 * math.sin(t * 0.13 + ph))) - blob.width / 2
            y = H * (0.15 + 0.7 * (0.5 + 0.5 * math.sin(t * 0.09 + ph * 1.7))) - blob.height / 2
            img.alpha_composite(blob, (int(x), int(y)))

        intro = ease_out(t / 0.9)

        # presenter photo + speaking ring
        lv = self.levels[min(f, len(self.levels) - 1)]
        ring = self.ring(lv)
        paste(img, ring, W / 2 - ring.width / 2, PHOTO_CY - ring.height / 2, intro)
        d = int(PHOTO_D * (0.85 + 0.15 * intro) * (1 + 0.012 * math.sin(t * 1.3)))
        if self.face_frames:
            fi = min(int(t * FACE_FPS), len(self.face_frames) - 1)
            fr = Image.open(os.path.join(FACE_DIR, self.face_frames[fi])).convert("RGB")
            fr = fr.resize((PHOTO_D * 2, PHOTO_D * 2), Image.BICUBIC).convert("RGBA")
            fr.putalpha(self.face_mask)
            d = int(PHOTO_D * (0.85 + 0.15 * intro))
            ph = fr.resize((d, d), Image.BILINEAR)
        else:
            q = int(round(min(1.0, self.mouth[min(f, len(self.mouth) - 1)]) * 12))
            ph = self.mouth_imgs[q].resize((d, d), Image.BILINEAR)
            # gentle head motion: tiny tilt + bob, a bit livelier while speaking
            ang = 1.6 * math.sin(t * 0.9) + 0.8 * math.sin(t * 2.3) * lv
            ph = ph.rotate(ang, resample=Image.BICUBIC)
        paste(img, ph, W / 2 - d / 2, PHOTO_CY - d / 2, intro)
        paste(img, self.name, W / 2 - self.name.width / 2, PHOTO_CY + PHOTO_D / 2 + 26 + 20 * (1 - intro),
              intro)
        paste(img, self.role, W / 2 - self.role.width / 2, PHOTO_CY + PHOTO_D / 2 + 96 + 20 * (1 - intro),
              intro)

        for p in self.pills:
            a, ai = self.fade_alpha(t, p["t_in"], p["t_out"])
            paste(img, p["sprite"], p["x"], p["y"] - 14 * (1 - ai), a)

        paste(img, self.panel, PANEL[0], PANEL[1] + 40 * (1 - intro), intro)

        for e in self.elements:
            a, ai = self.fade_alpha(t, e["t_in"], e["t_out"], 0.4 if e.get("kind") else FADE)
            if a <= 0:
                continue
            x, y = e["x"], e["y"]
            if e.get("kind") in ("tile", "label", "desc"):
                x -= 40 * (1 - ai)
            elif e["key"] == "hero":
                y += 10 * math.sin(t * 2.0) + 30 * (1 - ai)
            else:
                y += 24 * (1 - ai)
            paste(img, e["sprite"], x, y, a)

        for s in self.subs:
            if s["t_in"] <= t < s["t_out"]:
                paste(img, s["sprite"], s["x"], s["y"])

        # progress bar
        pw = int((W - 160) * min(1, t / self.total))
        img.alpha_composite(self.track, (80, 1858))
        if pw > 6:
            img.alpha_composite(rounded((pw, 6), 3, ACCENT + (255,)), (80, 1858))

        out = img.convert("RGB")
        fade_end = min(1, (self.total - t) / 0.8)
        fade_start = min(1, t / 0.4)
        k = max(0, min(fade_end, fade_start))
        if k < 1:
            out = Image.blend(Image.new("RGB", out.size), out, k)
        return out


R = None


def render_segment(args):
    idx, f0, f1 = args
    path = os.path.join(BUILD, f"seg_{idx:02d}.mp4")
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset",
                          "medium", "-crf", "19", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in range(f0, f1):
        p.stdin.write(R.frame(f).tobytes())
    p.stdin.close()
    p.wait()
    return path


def main():
    global R
    preview = None
    if "--preview" in sys.argv:
        preview = [float(x) for x in sys.argv[sys.argv.index("--preview") + 1].split(",")]
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    print("Synthesizing voice...")
    timeline, audio, sr, total = build_audio()
    wav = os.path.join(BUILD, "voice.wav")
    write_wav(wav, audio, sr)
    n = int(math.ceil(total * FPS))
    print(f"Duration {total:.1f}s, {n} frames")
    R = Renderer(timeline, voice_levels(audio, sr, n), total, mouth_levels(audio, sr, n))

    if preview is not None:
        for sec in preview:
            path = os.path.join(BUILD, f"preview_{sec:05.1f}.png")
            R.frame(int(sec * FPS)).save(path)
            print(path)
        for s in timeline:
            print(f"{s['start']:6.1f}-{s['end']:6.1f}  {s['title']}")
        return

    workers = os.cpu_count() or 2
    nseg = workers * 2
    bounds = [round(n * i / nseg) for i in range(nseg + 1)]
    jobs = [(i, bounds[i], bounds[i + 1]) for i in range(nseg)]
    with mp.get_context("fork").Pool(workers) as pool:
        segs = []
        for path in pool.imap(render_segment, jobs):
            segs.append(path)
            print(f"  rendered {len(segs)}/{nseg}", flush=True)
    lst = os.path.join(BUILD, "segments.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{s}'\n" for s in segs)
    out = os.path.join(OUT, "izzati_slides_4-6_talking.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                    "-movflags", "+faststart", "-shortest", out], check=True)
    print("Done:", out)


if __name__ == "__main__":
    main()
