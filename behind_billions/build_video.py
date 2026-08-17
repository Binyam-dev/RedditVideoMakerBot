from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from kokoro import KPipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
ASSETS = ROOT / "assets"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

W, H, FPS = 1080, 1920, 30
VOICE = "am_michael"  # warm American male Kokoro voice; original model voice, not a real-person imitation
SPEED = 0.91
PAUSE = 0.28

SEGMENTS = [
    ("The universe looks orderly because almost everything we see is lit by a star.", "milky way stars"),
    ("But some worlds have no sun at all. They drift through interstellar darkness, bound to no star.", "rogue planet exoplanet artist concept"),
    ("Astronomers call them rogue planets. Some may have been thrown out of young solar systems. Others may have formed alone.", "exoplanet dark planet"),
    ("They are nearly impossible to see directly. So scientists often find them by gravity, not light.", "gravitational lensing galaxy"),
    ("When one crosses in front of a distant star, its gravity briefly magnifies that background light. The effect is called microlensing.", "gravitational microlensing"),
    ("Those tiny flashes suggest our galaxy could contain enormous numbers of wandering worlds.", "milky way deep field"),
    ("A rogue planet would be brutally cold at the surface. Yet a thick atmosphere, internal heat, or ice could trap warmth below.", "icy moon europa surface"),
    ("That means some sunless worlds might even hide liquid water beneath frozen crusts, far from any sunrise.", "europa subsurface ocean"),
    ("Worlds without suns are not science fiction. They are part of the real galaxy around us — silent, dark, and still waiting to be found.", "dark exoplanet space"),
]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def sec_to_srt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def download_nasa_image(query: str, dst: Path) -> bool:
    try:
        r = requests.get(
            "https://images-api.nasa.gov/search",
            params={"q": query, "media_type": "image"},
            timeout=25,
            headers={"User-Agent": "BehindBillions/1.0"},
        )
        r.raise_for_status()
        items = r.json().get("collection", {}).get("items", [])
        for item in items[:10]:
            links = item.get("links") or []
            for link in links:
                href = link.get("href", "")
                if href.startswith("https://") and link.get("render") == "image":
                    ir = requests.get(href, timeout=35, headers={"User-Agent": "BehindBillions/1.0"})
                    if ir.ok and len(ir.content) > 30_000:
                        dst.write_bytes(ir.content)
                        return True
    except Exception as e:
        print("NASA image lookup failed for", query, e)
    return False


def procedural_space(dst: Path, seed: int, variant: int) -> None:
    rng = random.Random(seed)
    im = Image.new("RGB", (W, H), (3, 5, 12))
    draw = ImageDraw.Draw(im)

    # star field
    for _ in range(1150):
        x = rng.randrange(W)
        y = rng.randrange(H)
        b = rng.randrange(90, 255)
        rr = rng.choices([1, 1, 1, 2, 2, 3], weights=[6, 6, 6, 2, 1, 0.2])[0]
        tint = rng.choice([(b, b, b), (b, b, min(255, b + 20)), (min(255, b + 15), b, b)])
        draw.ellipse((x-rr, y-rr, x+rr, y+rr), fill=tint)

    # diffuse nebula clouds
    fog = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fog)
    for _ in range(45):
        x = rng.randrange(-200, W + 200)
        y = rng.randrange(-200, H + 200)
        r = rng.randrange(90, 330)
        col = rng.choice([(25, 55, 95, 22), (80, 40, 95, 18), (25, 90, 115, 16)])
        fd.ellipse((x-r, y-r, x+r, y+r), fill=col)
    fog = fog.filter(ImageFilter.GaussianBlur(90))
    im = Image.alpha_composite(im.convert("RGBA"), fog).convert("RGB")

    draw = ImageDraw.Draw(im)
    if variant == 3:  # microlensing / Einstein ring
        cx, cy = W//2, H//2 - 80
        for rad, alpha in [(250, 80), (240, 130), (230, 220)]:
            ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            rd = ImageDraw.Draw(ring)
            rd.ellipse((cx-rad, cy-rad, cx+rad, cy+rad), outline=(245, 210, 145, alpha), width=6)
            ring = ring.filter(ImageFilter.GaussianBlur(max(1, (250-rad)//2)))
            im = Image.alpha_composite(im.convert("RGBA"), ring).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.ellipse((cx-22, cy-22, cx+22, cy+22), fill=(255, 245, 215))
    else:
        # rogue planet with directional rim light
        cx = int(W * (0.60 if variant % 2 else 0.47))
        cy = int(H * (0.48 if variant % 3 else 0.55))
        rad = 310 if variant % 2 else 360
        planet = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(planet)
        pd.ellipse((cx-rad, cy-rad, cx+rad, cy+rad), fill=(8, 13, 22, 255))
        for k in range(45):
            rr = rad - k * 4
            if rr <= 0:
                break
            a = max(0, 110 - k * 2)
            pd.arc((cx-rr, cy-rr, cx+rr, cy+rr), 205, 330, fill=(70, 130, 190, a), width=7)
        if variant in (6, 7):
            # cracked-ice hints
            for _ in range(35):
                x1 = rng.randint(cx-rad//2, cx+rad//2)
                y1 = rng.randint(cy-rad//2, cy+rad//2)
                x2 = x1 + rng.randint(-150, 150)
                y2 = y1 + rng.randint(-120, 120)
                pd.line((x1, y1, x2, y2), fill=(85, 140, 175, 65), width=2)
        im = Image.alpha_composite(im.convert("RGBA"), planet).convert("RGB")

    im.save(dst, quality=94)


def normalize_image(src: Path, dst: Path, seed: int, variant: int) -> None:
    try:
        im = Image.open(src).convert("RGB")
        # Upscale/crop to vertical; blur a full-frame copy as background and layer the source sharply over it.
        bg = im.copy()
        scale = max(W / bg.width, H / bg.height)
        bg = bg.resize((int(bg.width * scale), int(bg.height * scale)), Image.Resampling.LANCZOS)
        x0 = max(0, (bg.width - W)//2)
        y0 = max(0, (bg.height - H)//2)
        bg = bg.crop((x0, y0, x0+W, y0+H)).filter(ImageFilter.GaussianBlur(18))
        bg = ImageEnhance.Brightness(bg).enhance(0.52)

        fg = im.copy()
        scale = min((W * 0.98) / fg.width, (H * 0.84) / fg.height)
        fg = fg.resize((max(1,int(fg.width*scale)), max(1,int(fg.height*scale))), Image.Resampling.LANCZOS)
        canvas = bg.convert("RGBA")
        fx = (W - fg.width)//2
        fy = (H - fg.height)//2
        canvas.alpha_composite(fg.convert("RGBA"), (fx, fy))
        canvas.convert("RGB").save(dst, quality=94)
    except Exception as e:
        print("Image normalize failed; using procedural fallback", e)
        procedural_space(dst, seed, variant)


def make_title_card(dst: Path) -> None:
    procedural_space(dst, 90210, 1)
    im = Image.open(dst).convert("RGB")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle((0, 0, W, H), fill=(0, 0, 0, 58))
    try:
        font_brand = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 88)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except Exception:
        font_brand = font_title = font_sub = ImageFont.load_default()
    od.text((70, 120), "BEHIND BILLIONS", font=font_brand, fill=(225, 176, 68, 255))
    title = "THERE ARE\nWORLDS WITH\nNO SUN"
    od.multiline_text((70, 980), title, font=font_title, fill=(245, 245, 245, 255), spacing=12)
    od.text((72, 1325), "THE ROGUE PLANETS", font=font_sub, fill=(225, 176, 68, 255))
    Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB").save(dst, quality=95)


def main() -> None:
    print("Generating narration with Kokoro", VOICE)
    pipeline = KPipeline(lang_code="a")
    wavs: list[Path] = []
    durations: list[float] = []

    for i, (text, _) in enumerate(SEGMENTS):
        pieces = []
        for _, _, audio in pipeline(text, voice=VOICE, speed=SPEED, split_pattern=r"\n+"):
            pieces.append(np.asarray(audio, dtype=np.float32))
        if not pieces:
            raise RuntimeError(f"Kokoro produced no audio for segment {i}")
        audio = np.concatenate(pieces)
        # consistent peak normalization
        peak = float(np.max(np.abs(audio))) or 1.0
        audio = np.clip(audio * min(1.0, 0.92 / peak), -1.0, 1.0)
        p = OUT / f"narr_{i:02d}.wav"
        sf.write(p, audio, 24000)
        dur = len(audio) / 24000.0
        wavs.append(p)
        durations.append(dur + PAUSE)
        print(i, f"{dur:.2f}s", text)

    # Title card + NASA imagery/fallbacks
    title = ASSETS / "title.jpg"
    make_title_card(title)
    scene_paths: list[Path] = []
    for i, (_, query) in enumerate(SEGMENTS):
        raw = ASSETS / f"raw_{i:02d}.jpg"
        scene = ASSETS / f"scene_{i:02d}.jpg"
        if download_nasa_image(query, raw):
            normalize_image(raw, scene, seed=1000+i, variant=i)
        else:
            procedural_space(scene, seed=1000+i, variant=i)
        scene_paths.append(scene)

    # prepend a short visual-only title but keep narration beginning immediately under it
    # video scene lengths follow narration segment lengths exactly.
    clips: list[Path] = []
    for i, (scene, dur) in enumerate(zip(scene_paths, durations)):
        clip = OUT / f"clip_{i:02d}.mp4"
        frames = max(1, int(math.ceil(dur * FPS)))
        direction = 1 if i % 2 == 0 else -1
        zexpr = "min(zoom+0.0006,1.10)" if direction > 0 else "if(lte(on,1),1.10,max(zoom-0.00055,1.0))"
        vf = (
            f"scale=1400:2489:force_original_aspect_ratio=increase,crop=1400:2489,"
            f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={W}x{H}:fps={FPS},format=yuv420p"
        )
        run(["ffmpeg", "-y", "-loop", "1", "-i", str(scene), "-t", f"{dur:.3f}", "-vf", vf,
             "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(clip)])
        clips.append(clip)

    concat_v = OUT / "video_concat.txt"
    concat_v.write_text("".join(f"file '{p.as_posix()}'\n" for p in clips))
    visual = OUT / "visual.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_v), "-c", "copy", str(visual)])

    # narration concat with explicit short pauses
    concat_inputs: list[str] = []
    filter_parts: list[str] = []
    for i, p in enumerate(wavs):
        concat_inputs += ["-i", str(p)]
        filter_parts.append(f"[{i}:a]apad=pad_dur={PAUSE},atrim=duration={durations[i]:.3f}[a{i}]")
    labels = "".join(f"[a{i}]" for i in range(len(wavs)))
    filt = ";".join(filter_parts) + f";{labels}concat=n={len(wavs)}:v=0:a=1[narr]"
    narration = OUT / "narration.wav"
    run(["ffmpeg", "-y", *concat_inputs, "-filter_complex", filt, "-map", "[narr]", "-ar", "48000", str(narration)])

    total = sum(durations)

    # Original ambient bed: low harmonic drone + filtered pink noise; kept intentionally subtle.
    ambient = OUT / "ambient.wav"
    af = (
        f"sine=frequency=49:sample_rate=48000:duration={total:.3f},volume=0.025[a0];"
        f"sine=frequency=98:sample_rate=48000:duration={total:.3f},volume=0.010[a1];"
        f"anoisesrc=color=pink:sample_rate=48000:duration={total:.3f},lowpass=f=850,highpass=f=70,volume=0.008[a2];"
        f"[a0][a1][a2]amix=inputs=3:normalize=0,afade=t=in:st=0:d=2,afade=t=out:st={max(0,total-3):.3f}:d=3[amb]"
    )
    run(["ffmpeg", "-y", "-filter_complex", af, "-map", "[amb]", str(ambient)])

    mixed = OUT / "mix.wav"
    run(["ffmpeg", "-y", "-i", str(narration), "-i", str(ambient),
         "-filter_complex", "[0:a]loudnorm=I=-16:TP=-1.5:LRA=9[n];[1:a]volume=0.55[a];[n][a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[out]",
         "-map", "[out]", "-ar", "48000", str(mixed)])

    # Accurate segment-level captions based on actual generated speech durations.
    srt = OUT / "captions.srt"
    t = 0.0
    lines = []
    for i, ((text, _), dur) in enumerate(zip(SEGMENTS, durations), start=1):
        spoken = dur - PAUSE
        lines.append(str(i))
        lines.append(f"{sec_to_srt(t)} --> {sec_to_srt(t + spoken)}")
        # line-wrap for readable mobile captions
        lines.append("\n".join(textwrap.wrap(text, width=40)))
        lines.append("")
        t += dur
    srt.write_text("\n".join(lines), encoding="utf-8")

    final = OUT / "BehindBillions_001_ThereAreWorldsWithNoSun.mp4"
    subtitle_style = "FontName=DejaVu Sans,FontSize=17,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00101010,BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=160"
    vf = (
        f"subtitles={srt.as_posix()}:force_style='{subtitle_style}',"
        "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        "text='BEHIND BILLIONS':fontcolor=0xE1B044:fontsize=30:x=55:y=70:"
        "box=1:boxcolor=black@0.28:boxborderw=12"
    )
    run(["ffmpeg", "-y", "-i", str(visual), "-i", str(mixed), "-vf", vf,
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
         "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", "-shortest", str(final)])

    # thumbnail
    thumb = OUT / "BehindBillions_001_thumbnail.jpg"
    shutil.copyfile(scene_paths[1], thumb)

    # machine-verifiable QC metadata
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size,bit_rate:stream=index,codec_name,codec_type,width,height,r_frame_rate,sample_rate,channels",
        "-of", "json", str(final)
    ], text=True)
    qc = json.loads(probe)
    qc["script_segments"] = len(SEGMENTS)
    qc["voice"] = VOICE
    qc["voice_policy"] = "original Kokoro preset; no real-person imitation"
    qc["source_policy"] = "NASA Images API where available, procedural original space art fallback"
    (OUT / "qc.json").write_text(json.dumps(qc, indent=2))
    print(json.dumps(qc, indent=2))

    # Hard QC gates
    vstreams = [s for s in qc.get("streams", []) if s.get("codec_type") == "video"]
    astreams = [s for s in qc.get("streams", []) if s.get("codec_type") == "audio"]
    duration = float(qc["format"]["duration"])
    assert vstreams and vstreams[0].get("width") == W and vstreams[0].get("height") == H
    assert vstreams[0].get("codec_name") == "h264"
    assert astreams and astreams[0].get("codec_name") == "aac"
    assert 35 <= duration <= 120
    assert final.stat().st_size > 5_000_000
    print("QC PASS", final, final.stat().st_size, duration)


if __name__ == "__main__":
    main()
