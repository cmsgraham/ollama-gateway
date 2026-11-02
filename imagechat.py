"""Image chat (2026-11-01): type what you want, get a picture, type a fix, get it corrected.

    you: "an old fisherman mending a net at dawn"
      -> the prompt writer (Claude Haiku, or a local model) turns it into a FLUX.2 prompt
      -> ComfyUI (Image mode) renders it, repairs faces and hands, upscales 2x
    you: "his left hand looks wrong, and make the sky more orange"
      -> the writer decides: EDIT the last image (FLUX.2 reference edit, same picture, local
         change) or REFINE (rewritten prompt, same seed) or NEW (a different picture)

Each turn is a job on one worker thread (ComfyUI runs one graph at a time anyway). Sessions
are JSON files under SESS_DIR; images stay where ComfyUI saves them (output/imagechat/<sid>/).
The writer is Claude by default because in Image mode ComfyUI holds both cards: a local
writer only fits when the cards have room.
"""
from __future__ import annotations

import json
import os
import queue
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid

COMFY_URL = os.environ.get("IMAGECHAT_COMFY_URL", "http://127.0.0.1:8188")
COMFY_DIR = os.path.expanduser(os.environ.get("IMAGECHAT_COMFY_DIR", "~/comfyui"))
SESS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagechat")
CLAUDE = os.path.expanduser("~/.local/bin/claude")
GATEWAY_V1 = "http://127.0.0.1:11434/v1"
SUB = "imagechat"
# quality renders at ~1.5 MP: more pixels per hand and face is the biggest single lever on anatomy
# (2026-11-01: four overlapping hands merged at 1 MP); 2 MP cost ~2.5x per step
SIZES = {"square": (1216, 1216), "portrait": (1056, 1408), "landscape": (1408, 1056),
         "wide": (1664, 928), "tall": (928, 1664)}
# FLUX.2 Turbo LoRA: 8 steps instead of 20 (~2.5x faster, base and repair passes alike)
TURBO_LORA, TURBO_STEPS, FULL_STEPS = "Flux2TurboComfyv2.safetensors", 8, 20
DRAFT_SIZES = {"square": (1024, 1024), "portrait": (896, 1152), "landscape": (1152, 896),
               "wide": (1344, 768), "tall": (768, 1344)}
HISTORY_TURNS = 8

WRITER_SYSTEM = """You are the prompt writer of a local text-to-image tool (FLUX.2 dev). The user chats with
you; you decide what to render and write the prompt the image model sees.

Reply with ONE JSON object and nothing else:
{"mode": "new" | "refine" | "edit",
 "prompt": "<what the image model receives>",
 "aspect": "square" | "portrait" | "landscape" | "wide" | "tall",
 "reply": "<one short sentence to the user: what you are rendering or changing>"}

mode:
- "new": the user wants a different picture (first request, or a new subject/scene).
- "edit": a LOCAL change to the last image that must keep everything else the same: fix a
  hand or face, change a color, add/remove one object, change an expression. The prompt is an
  edit instruction for FLUX.2's reference editing, e.g. "Change the man's shirt to dark red.
  Keep his face, pose, background, lighting and framing exactly the same."
  For a malformed hand or face say exactly what is wrong and what correct looks like
  ("the left hand holding the cup has five fingers, natural knuckles, thumb wrapped around the handle").
- "refine": a global change to the last picture (style, lighting, time of day, camera, mood,
  composition) - rewrite the WHOLE prompt with the change; the same seed keeps the layout close.

Prompt craft for "new"/"refine" (FLUX.2 reads natural prose, up to ~120 words):
subject first and specific (age, build, clothing, expression), then action and pose, then the
setting, then light, camera and lens, then style. People: describe faces and hands concretely
and in natural poses (hands relaxed or holding something simple), avoid crowds of tiny faces
unless asked. Photographic requests: real camera language (35mm, 85mm portrait lens, f/2,
golden hour, overcast soft light). Never add text/logos unless asked. Keep what the user
asked earlier unless they change it. aspect: pick what suits the scene unless the user asked
(keep the previous aspect for "edit"). Write the prompt in English whatever language the user
writes in; write "reply" in the user's language."""

_jobs: "queue.Queue[tuple[str, int]]" = queue.Queue()
_lock = threading.Lock()
_worker = None


def _now():
    return time.time()


# ---------- sessions ----------

def _path(sid):
    if not re.fullmatch(r"[a-f0-9]{12}", sid or ""):
        raise ValueError("bad session id")
    return os.path.join(SESS_DIR, f"{sid}.json")


def load(sid):
    with open(_path(sid)) as fh:
        return json.load(fh)


def save(s):
    os.makedirs(SESS_DIR, exist_ok=True)
    s["updated"] = _now()
    tmp = _path(s["id"]) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(s, fh, indent=1)
    os.replace(tmp, _path(s["id"]))


def sessions():
    out = []
    if os.path.isdir(SESS_DIR):
        for f in os.listdir(SESS_DIR):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(SESS_DIR, f)) as fh:
                        s = json.load(fh)
                except (OSError, ValueError):
                    continue
                last = next((t for t in reversed(s["turns"]) if t.get("image")), None)
                out.append({"id": s["id"], "title": s.get("title", ""), "updated": s.get("updated", 0),
                            "turns": len(s["turns"]), "thumb": (last or {}).get("image"),
                            "thumb_preview": (last or {}).get("preview")})
    return sorted(out, key=lambda x: -x["updated"])


def _update_turn(sid, i, **kw):
    with _lock:
        s = load(sid)
        s["turns"][i].update(kw)
        save(s)


def send(text, sid=None, options=None):
    """Add a user turn and queue its job. Returns (sid, turn index)."""
    text = (text or "").strip()
    if not text:
        raise ValueError("empty message")
    # prompt: render this exact prompt, no writer (the "variation" button)
    # draft: 1 MP, no repair - about a third of the time, for trying ideas
    opts = {"repair": True, "draft": False, "writer": "claude", "aspect": "", "seed": None, "mode": "",
            "prompt": ""}
    opts.update({k: v for k, v in (options or {}).items() if k in opts})
    with _lock:
        if sid:
            s = load(sid)
        else:
            s = {"id": uuid.uuid4().hex[:12], "title": text[:60], "created": _now(), "turns": []}
        s["turns"].append({"text": text, "options": opts, "status": "queued", "at": _now()})
        save(s)
        i = len(s["turns"]) - 1
    _ensure_worker()
    _jobs.put((s["id"], i))
    return s["id"], i


# ---------- the prompt writer ----------

def _history(s, upto):
    lines = []
    for t in s["turns"][max(0, upto - HISTORY_TURNS):upto]:
        lines.append(f"USER: {t['text']}")
        if t.get("prompt"):
            lines.append(f"YOU ({t.get('mode')}, {t.get('aspect')}): {t['prompt']}")
            if t.get("status") != "done":
                lines.append(f"(that render {t.get('status')})")
    return "\n".join(lines)


def _parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"the prompt writer gave no JSON: {text[:200]!r}")
    d = json.loads(m.group(0))
    if not isinstance(d.get("prompt"), str) or not d["prompt"].strip():
        raise ValueError("the prompt writer gave no prompt")
    d["mode"] = d.get("mode") if d.get("mode") in ("new", "refine", "edit") else "new"
    d["aspect"] = d.get("aspect") if d.get("aspect") in SIZES else "square"
    return d


def write_prompt(s, i, writer="claude"):
    hist = _history(s, i)
    has_image = any(t.get("image") for t in s["turns"][:i])
    msg = (f"Conversation so far:\n{hist}\n\n" if hist else "") + \
          f"USER: {s['turns'][i]['text']}\n\n" + \
          ("" if has_image else "(There is no previous image: mode must be \"new\".)\n") + \
          "Reply with the JSON object only."
    if writer == "claude":
        r = subprocess.run([CLAUDE, "-p", msg, "--model", "haiku", "--output-format", "json",
                            "--tools", "", "--max-turns", "1", "--no-session-persistence",
                            "--system-prompt", WRITER_SYSTEM],
                           capture_output=True, text=True, timeout=120, cwd="/tmp")
        try:
            out = json.loads(r.stdout)
        except ValueError:
            raise RuntimeError(f"claude failed: {(r.stderr or r.stdout)[-300:]}")
        if out.get("is_error"):
            raise RuntimeError(f"claude: {out.get('result')}")
        d = _parse(out.get("result", ""))
    else:                                               # a local model through this gateway
        body = {"model": writer, "temperature": 0.7, "stream": False,
                "messages": [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": msg}],
                "response_format": {"type": "json_object"}}
        req = urllib.request.Request(f"{GATEWAY_V1}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            d = _parse(json.loads(resp.read())["choices"][0]["message"]["content"])
    if not has_image:
        d["mode"] = "new"
    return d


# ---------- ComfyUI graphs (FLUX.2 dev; settings from recipes/people_test.py) ----------

FACE, HAND = "bbox/face_yolov8m.pt", "bbox/hand_yolov8s.pt"


# Each repair pass gets its OWN prompt. With the scene prompt a hand crop was redrawn as the
# scene: a tiny grandmother and boy appeared on the dough (2026-11-01).
FACE_PROMPT = ("close-up photograph of a human face, natural proportions, clear symmetrical eyes, "
               "realistic skin texture, sharp focus, same lighting")
HAND_PROMPT = ("close-up photograph of a human hand, anatomically correct, five distinct fingers with "
               "natural knuckles and fingernails, realistic skin, sharp focus, same lighting")


def _detailers(g, image, seed, steps=20):
    g["fd"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": FACE}}
    g["hd"] = {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": HAND}}
    for k, text in (("facep", FACE_PROMPT), ("handp", HAND_PROMPT)):
        g[k + "e"] = {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["clip", 0]}}
        g[k] = {"class_type": "FluxGuidance", "inputs": {"conditioning": [k + "e", 0], "guidance": 4.0}}
    common = {"model": ["unet", 0], "clip": ["clip", 0], "vae": ["vae", 0], "positive": ["facep", 0],
              "negative": ["neg", 0], "guide_size": 768, "guide_size_for": True, "max_size": 1024,
              "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
              "feather": 5, "noise_mask": True, "force_inpaint": True, "bbox_threshold": 0.5,
              "bbox_dilation": 10, "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1",
              "sam_dilation": 0, "sam_threshold": 0.93, "sam_bbox_expansion": 0,
              "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False",
              # drop_size 64: a real face/hand in a 1-2 MP picture is far larger; the 2026-11-01 tomato
              # had four 30 px false "hands", each upscaled 8x and redrawn (~6 min wasted)
              "drop_size": 64, "wildcard": "", "cycle": 1}
    g["face"] = {"class_type": "FaceDetailer", "inputs": {**common, "image": image, "bbox_detector": ["fd", 0],
                                                          "denoise": 0.35}}
    # hands need enough strength to redraw fingers, not only retouch them
    g["hand"] = {"class_type": "FaceDetailer", "inputs": {**common, "image": ["face", 0], "positive": ["handp", 0],
                                                          "bbox_detector": ["hd", 0], "denoise": 0.5,
                                                          "steps": steps + 4 if steps >= 20 else steps,
                                                          "bbox_crop_factor": 2.5}}
    g["upm"] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharpV2.safetensors"}}
    g["up4"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["upm", 0], "image": ["hand", 0]}}
    g["up2"] = {"class_type": "ImageScaleBy", "inputs": {"image": ["up4", 0], "upscale_method": "lanczos",
                                                         "scale_by": 0.5}}
    return ["up2", 0]


def flux2_graph(prompt, w, h, seed, prefix, repair=True, ref_image=None, turbo=True):
    """ref_image: a file name in ComfyUI's input dir -> FLUX.2 reference edit of that picture."""
    g = {
        "unet0": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2_dev_fp8mixed.safetensors",
                                                         "weight_dtype": "default"}},
        "clip0": {"class_type": "CLIPLoader", "inputs": {"clip_name": "mistral_3_small_flux2_fp8.safetensors",
                                                          "type": "flux2"}},
        "clip": {"class_type": "SelectCLIPDevice", "inputs": {"clip": ["clip0", 0], "device": "gpu:1"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "enc": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
    }
    if turbo:
        g["unet"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet0", 0], "lora_name": TURBO_LORA,
                                                                    "strength_model": 1.0}}
    else:
        g["unet"] = g.pop("unet0")
    steps = TURBO_STEPS if turbo else FULL_STEPS
    cond = ["enc", 0]
    if ref_image:
        g["ref"] = {"class_type": "LoadImage", "inputs": {"image": ref_image}}
        g["refs"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["ref", 0], "upscale_method": "lanczos",
                                                                         "megapixels": 1.0, "resolution_steps": 16}}
        g["refl"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["refs", 0], "vae": ["vae", 0]}}
        g["refc"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": cond, "latent": ["refl", 0]}}
        cond = ["refc", 0]
    g.update({
        "pos": {"class_type": "FluxGuidance", "inputs": {"conditioning": cond, "guidance": 4.0}},
        "neg": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["enc", 0]}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["pos", 0]}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "sigmas": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": w, "height": h}},
        "latent": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0],
                   "sampler": ["sampler", 0], "sigmas": ["sigmas", 0], "latent_image": ["latent", 0]}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save_base": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix + "_base"}},
    })
    if repair:
        g["save_fixed"] = {"class_type": "SaveImage", "inputs": {"images": _detailers(g, ["dec", 0], seed, steps),
                                                                 "filename_prefix": prefix + "_fixed"}}
    return g


# ---------- ComfyUI ----------

def _comfy(path, body=None, timeout=30):
    req = urllib.request.Request(COMFY_URL + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return json.loads(raw) if raw.strip() else {}


def comfy_up():
    try:
        _comfy("/system_stats", timeout=3)
        return True
    except Exception:
        return False


def _run(graph, on_wait=None):
    pid = _comfy("/prompt", {"prompt": graph})["prompt_id"]
    while True:
        h = _comfy(f"/history/{pid}").get(pid)
        if h and h.get("status", {}).get("completed") is not None:
            st = h["status"]
            if st.get("status_str") != "success":
                msgs = [m[1].get("exception_message", "") for m in st.get("messages", [])
                        if m[0] == "execution_error"]
                raise RuntimeError("ComfyUI: " + ("; ".join(msgs) or "the render failed")[:600])
            files = {}
            for node, out in (h.get("outputs") or {}).items():
                for im in out.get("images") or []:
                    files[node] = f"{im.get('subfolder')}/{im['filename']}".lstrip("/")
            return files
        if on_wait:
            on_wait()
        time.sleep(2)


def _preview(rel):
    """A WebP copy beside the PNG (ComfyUI converts on /view): the 2x picture is ~7 MB, too heavy
    for a chat over Wi-Fi. None when it cannot be made; the page then shows the PNG."""
    if not rel:
        return None
    sub, name = os.path.split(rel)
    q = urllib.parse.urlencode({"filename": name, "subfolder": sub, "type": "output", "preview": "webp;82"})
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/view?{q}", timeout=60) as r:
            data = r.read()
    except Exception:
        return None
    out = os.path.splitext(rel)[0] + ".webp"
    with open(os.path.join(COMFY_DIR, "output", out), "wb") as fh:
        fh.write(data)
    return out


def _queue_position(pid_unknown=True):
    try:
        q = _comfy("/queue", timeout=5)
        return len(q.get("queue_running") or []), len(q.get("queue_pending") or [])
    except Exception:
        return 0, 0


# ---------- the worker ----------

def _process(sid, i):
    s = load(sid)
    t = s["turns"][i]
    o = t["options"]
    if not comfy_up():
        _update_turn(sid, i, status="error", error="ComfyUI is not running: switch the gateway to Image mode first.")
        return
    prev = next((x for x in reversed(s["turns"][:i]) if x.get("image")), None)
    if o.get("prompt"):
        d = {"prompt": o["prompt"], "mode": o.get("mode") or "new",
             "aspect": o.get("aspect") or (prev or {}).get("aspect") or "square", "reply": "Same prompt, new seed."}
    else:
        _update_turn(sid, i, status="writing", started=_now())
        try:
            d = write_prompt(s, i, o.get("writer") or "claude")
        except Exception as e:
            _update_turn(sid, i, status="error", error=f"prompt writer: {e}")
            return
    mode = o.get("mode") or d["mode"]
    if mode in ("edit", "refine") and not prev:
        mode = "new"
    aspect = o.get("aspect") or (prev.get("aspect") if (mode == "edit" and prev) else d["aspect"])
    sizes = DRAFT_SIZES if o.get("draft") else SIZES
    w, h = sizes.get(aspect, sizes["square"])
    seed = o.get("seed") or (prev["seed"] if mode in ("edit", "refine") and prev else random.randint(1, 2**31))
    ref = None
    if mode == "edit":
        src = os.path.join(COMFY_DIR, "output", prev.get("base_image") or prev["image"])
        ref = f"imagechat_{sid}_{i}.png"
        shutil.copyfile(src, os.path.join(COMFY_DIR, "input", ref))
    _update_turn(sid, i, status="rendering", mode=mode, prompt=d["prompt"], reply=d.get("reply", ""),
                 aspect=aspect, seed=seed, render_started=_now())
    graph = flux2_graph(d["prompt"], w, h, seed, f"{SUB}/{sid}/{i:03d}",
                        repair=o.get("repair", True) and not o.get("draft"),
                        ref_image=ref)
    try:
        files = _run(graph)
    except Exception as e:
        _update_turn(sid, i, status="error", error=str(e))
        return
    base = files.get("save_base")
    final = files.get("save_fixed") or base
    _update_turn(sid, i, status="done", image=final, base_image=base, preview=_preview(final), finished=_now())


def _loop():
    while True:
        sid, i = _jobs.get()
        try:
            _process(sid, i)
        except Exception as e:                       # never let the worker die
            try:
                _update_turn(sid, i, status="error", error=repr(e))
            except Exception:
                pass


def _ensure_worker():
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, name="imagechat", daemon=True)
            _worker.start()


def recover():
    """At start: turns left mid-job by a restart are marked, not silently lost."""
    if not os.path.isdir(SESS_DIR):
        return
    for f in os.listdir(SESS_DIR):
        if not f.endswith(".json"):
            continue
        sid = f[:-5]
        try:
            s = load(sid)
        except Exception:
            continue
        changed = False
        for t in s["turns"]:
            if t.get("status") in ("queued", "writing", "rendering"):
                t["status"], t["error"] = "error", "interrupted by a gateway restart: send it again"
                changed = True
        if changed:
            save(s)


def image_path(rel):
    """A file under ComfyUI's output/imagechat, or None."""
    root = os.path.realpath(os.path.join(COMFY_DIR, "output", SUB))
    p = os.path.realpath(os.path.join(COMFY_DIR, "output", rel or ""))
    return p if p.startswith(root + os.sep) and os.path.isfile(p) else None
