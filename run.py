# SaladCloud worker for the Z-Image Turbo realistic-photo pipeline.
#
# Port of ~/workspace/modal-zimage/modal_zimage.py with the Modal SDK removed.
# Settled production spec is preserved exactly:
# - Model: dimitribarbot/Z-Image-Turbo-BF16, torch_dtype=bfloat16
#   (float16 is unusable for Z-Image: NaN latents, pure-black output).
# - Offload: none (whole model on the 24GB GPU).
# - 768x1024 default, 9 steps, guidance_scale 0.0, NO negative prompt
#   (Turbo is distilled and ignores negatives).
# - VAE slicing + tiling on (1152x1536 VAE-decode OOM fix).
# - Delivery: Telegram sendPhoto via urllib; credentials come from the
#   BOT_TOKEN / CHAT_ID environment variables only, never logged.
#
# Configuration is via environment variables (set in the Salad Portal
# under Environment Variables):
#   PHASE=smoke|full        default smoke (512x768, 1 image, seed 1001)
#   PROMPT=<text>           single prompt rendered once per seed
#   PROMPTS_JSON=<json list> per-image prompts, paired with seeds by index
#   SEEDS=1001,1002,...     default [1001, 1002, 1003] in full phase
#   SEEDS=random|random:N   N random seeds (drawn seeds are printed and
#                           included in each photo caption / PNG metadata)
#   WIDTH / HEIGHT          full-phase size, default 768x1024
#   MODEL_REPO              default dimitribarbot/Z-Image-Turbo-BF16
#   ALT_TRANSFORMER_URL     optional: URL of a single-file transformer
#                           safetensors (e.g. a Civitai Z-Image Turbo
#                           finetune). When set, it replaces the base
#                           repo's transformer; text encoder / VAE /
#                           scheduler / tokenizer still come from
#                           MODEL_REPO, assembled locally at startup.
#   CIVITAI_TOKEN           optional Civitai API key, appended to the
#                           download URL when it points at civitai
#                           (portal-only secret, never logged)
#   LORA_URLS               optional comma-separated URLs of LoRA
#                           safetensors files (e.g. Civitai download
#                           URLs; CIVITAI_TOKEN is appended the same
#                           way). Loaded in order as adapters.
#   LORA_SCALES             optional comma-separated floats matching
#                           LORA_URLS (default 1.0 each)
#   STEPS                   default 9
#   BOT_TOKEN / CHAT_ID     Telegram delivery (optional; skipped if unset)
#   EXIT_AFTER_DONE=1       exit after DONE instead of sleeping
#   SALAD_API_KEY           Salad API key for self-stop (portal-only secret)
#   SALAD_ORG               default fooocus99
#   SALAD_PROJECT           default default
#   SALAD_GROUP             default muse-zimage001
#
# Self-stop (candidate B, approved 2026-12-01, ordered 2026-12-04): when
# SALAD_API_KEY is set, after DONE (or after a FATAL) the worker POSTs to
# the Salad API stop endpoint for its own container group and exits, so
# billing ends without a manual Portal stop. Verified against the
# official SDK: POST /api/public/organizations/{org}/projects/{project}
# /containers/{group}/stop, header "Salad-Api-Key", success = 202.
# Without a key (or if the stop call fails) it falls back to DONE_SLEEP:
# the process sleeps instead of exiting, so the Salad replica does not
# restart-loop and re-send the same images; stop the group manually.

import functools
import json
import os
import shutil
import time
import traceback
import urllib.request
import uuid
from pathlib import Path

print = functools.partial(print, flush=True)

MODEL_REPO_DEFAULT = "dimitribarbot/Z-Image-Turbo-BF16"
SMOKE_PROMPT = (
    "Photorealistic candid photo of a 28-year-old Japanese woman sitting "
    "by a cafe window, natural makeup, clean made-up SNS-polished skin "
    "with faint visible texture and a slight matte feel, soft window "
    "light on her face, looking directly at the camera"
)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _telegram_send(token, chat_id, path, caption):
    """Send one image via Telegram (urllib multipart, no deps).

    Token/chat id are never printed. Failures are logged, never fatal.
    """
    if not token or not chat_id:
        print("TG_SKIP: secret values missing")
        return False
    try:
        boundary = uuid.uuid4().hex
        body = b""

        def field(n, v):
            return (
                f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="{n}"\r\n\r\n{v}\r\n'
            ).encode()

        body += field("chat_id", chat_id)
        body += field("caption", caption)
        body += (
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="photo"; filename="{path.name}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        body += path.read_bytes() + b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            print("UPLOAD_TELEGRAM:", r.status, path.name)
            return True
    except Exception:
        print("UPLOAD_TELEGRAM_FAIL:", path.name)
        traceback.print_exc()
        return False


def _telegram_text(token, chat_id, text):
    """Send a plain-text message via Telegram, chunked to the 4096 limit.

    Used to report full tracebacks: Salad's log export has repeatedly
    dropped the inner load traceback lines, while Telegram delivery is
    already proven in this worker. Failures are logged, never fatal.
    """
    if not token or not chat_id:
        print("TG_TEXT_SKIP: secret values missing")
        return False
    ok = True
    for i in range(0, len(text), 3500):
        chunk = text[i:i + 3500]
        try:
            body = json.dumps({"chat_id": chat_id, "text": chunk}).encode()
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data=body,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                print("TG_TEXT:", r.status, f"chunk@{i}")
        except Exception:
            ok = False
            print("TG_TEXT_FAIL:", f"chunk@{i}")
            traceback.print_exc()
    return ok


def _salad_group_url():
    org = (os.environ.get("SALAD_ORG") or "fooocus99").strip()
    project = (os.environ.get("SALAD_PROJECT") or "default").strip()
    group = (os.environ.get("SALAD_GROUP") or "muse-zimage001").strip()
    return (
        "https://api.salad.com/api/public/organizations/"
        f"{org}/projects/{project}/containers/{group}"
    )


def _salad_group_status(key):
    """GET the group and return its status string, or None if unknown."""
    try:
        req = urllib.request.Request(
            _salad_group_url(),
            method="GET",
            headers={"Salad-Api-Key": key},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        for candidate in (
            data.get("status"),
            (data.get("current_state") or {}).get("status"),
            (data.get("state") or {}).get("status")
            if isinstance(data.get("state"), dict)
            else data.get("state"),
        ):
            if candidate:
                return str(candidate)
    except Exception:
        print("SELF_STOP_STATUS_FAIL:")
        traceback.print_exc()
    return None


def _salad_self_stop():
    """Stop this worker's own container group via the Salad API, and
    HOLD (stay alive) until the group actually reports "stopped".

    v5 (2026-12-04): v4 exited as soon as the stop POST returned 202,
    and Salad restarted the exiting container before the stop took
    hold, so a whole extra generation cycle ran before the group
    finally stopped (measured in the v4 live test). Holding the
    process alive prevents that exit->restart race: the stop kills
    this container itself once it propagates. The stop POST is
    re-sent every ~2 minutes while holding; the group status is
    polled every 30 seconds for up to 12 minutes.

    Returns True when the group is confirmed stopped (or when this
    process is killed by the stop itself, which simply never returns).
    The key value is never printed. Any failure returns False and the
    caller falls back to DONE_SLEEP plus a Telegram warning.
    """
    key = (os.environ.get("SALAD_API_KEY") or "").strip()
    if not key:
        print("SELF_STOP: skipped (SALAD_API_KEY not set)")
        return False
    url = _salad_group_url() + "/stop"
    deadline = time.time() + 12 * 60
    last_post = 0.0
    while time.time() < deadline:
        if time.time() - last_post >= 120:
            last_post = time.time()
            try:
                req = urllib.request.Request(
                    url,
                    data=b"",
                    method="POST",
                    headers={
                        "Salad-Api-Key": key,
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    print("SELF_STOP_POST:", r.status)
            except Exception:
                print("SELF_STOP_POST_FAIL:")
                traceback.print_exc()
        status = _salad_group_status(key)
        print("SELF_STOP_STATUS:", status)
        if status and status.lower() == "stopped":
            print("SELF_STOP_CONFIRMED: group stopped")
            return True
        time.sleep(30)
    print("SELF_STOP_TIMEOUT: group did not reach stopped in 12 min")
    return False


def _download_file(url, dst, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            size = Path(dst).stat().st_size
            expected = r.headers.get("Content-Length")
            if expected is not None and size != int(expected):
                raise IOError(
                    f"truncated download: got {size}, expected {expected}"
                )
            return size
        except Exception as e:
            last = e
            print(f"ALT_DL retry {i + 1}: {type(e).__name__}: {e}")
            time.sleep(15)
    raise RuntimeError(f"alt transformer download failed: {last}")


def _authed_url(url):
    token = (os.environ.get("CIVITAI_TOKEN") or "").strip()
    if token and "civitai" in url and "token=" not in url:
        url += ("&" if "?" in url else "?") + "token=" + token
    return url


def _apply_loras(pipe):
    """Download and attach the LoRAs listed in LORA_URLS (if any).
    Runs inside the load retry loop, so an incompatible LoRA file
    surfaces as a Telegram traceback instead of a silent bad image."""
    urls = [
        u.strip()
        for u in (os.environ.get("LORA_URLS") or "").split(",")
        if u.strip()
    ]
    if not urls:
        return
    scales_raw = [
        s.strip()
        for s in (os.environ.get("LORA_SCALES") or "").split(",")
        if s.strip()
    ]
    scales = []
    for i in range(len(urls)):
        try:
            scales.append(float(scales_raw[i]))
        except (IndexError, ValueError):
            scales.append(1.0)
    names = []
    for i, url in enumerate(urls):
        name = f"lora{i}"
        d = Path(f"/tmp/lora{i}")
        d.mkdir(parents=True, exist_ok=True)
        dst = d / "adapter.safetensors"
        size = _download_file(_authed_url(url), str(dst))
        print(f"LORA_DL_OK[{i}]: {size / 2**20:.0f} MiB")
        pipe.load_lora_weights(
            str(d), weight_name="adapter.safetensors", adapter_name=name
        )
        names.append(name)
        print(f"LORA_LOADED[{i}]: scale {scales[i]}")
    pipe.set_adapters(names, adapter_weights=scales)
    print(f"LORA_ACTIVE: {list(zip(names, scales))}")


def _convert_comfyui_sd(sd):
    """Convert a ComfyUI-format Z-Image state dict to diffusers key
    names. ComfyUI (NextDiT) differences vs diffusers, verified
    against the base repo's 521-key index (the ComfyUI file is short
    exactly 210 keys = 34 attention blocks x 6 + embedder/final 6):
      x_embedder.*            -> all_x_embedder.2-1.*
      final_layer.*           -> all_final_layer.2-1.*
      attention.qkv.*         -> split in 3 -> attention.to_q/to_k/to_v.*
      attention.out.*         -> attention.to_out.0.*
      attention.q_norm.*      -> attention.norm_q.*
      attention.k_norm.*      -> attention.norm_k.*
    Everything else (layers/feed_forward w1-w3, refiners, t_embedder,
    cap_embedder, pad tokens) already matches 1:1."""
    out = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("x_embedder."):
            nk = "all_x_embedder.2-1." + nk[len("x_embedder."):]
        elif nk.startswith("final_layer."):
            nk = "all_final_layer.2-1." + nk[len("final_layer."):]
        if ".attention.qkv." in nk:
            stem = nk.split(".attention.qkv.")[0] + ".attention."
            suffix = nk.rsplit(".", 1)[-1]
            for name, part in zip(
                ("to_q", "to_k", "to_v"), v.chunk(3, dim=0)
            ):
                out[f"{stem}{name}.{suffix}"] = part.contiguous()
            continue
        nk = nk.replace(".attention.out.", ".attention.to_out.0.")
        nk = nk.replace(".attention.q_norm.", ".attention.norm_q.")
        nk = nk.replace(".attention.k_norm.", ".attention.norm_k.")
        out[nk] = v
    return out


def _prepare_alt_model(repo, url):
    """Download a single-file transformer safetensors (e.g. a Civitai
    Z-Image Turbo finetune), assemble a full diffusers tree with the
    base repo's remaining components, and return the local directory
    to load. Raises on unrecognised key formats so failures surface as
    a Telegram traceback instead of silently loading random weights."""
    url = _authed_url(url)
    dst = "/tmp/alt_transformer.safetensors"
    t0 = time.time()
    size = _download_file(url, dst)
    print(f"ALT_DL_OK: {size / 2**30:.2f} GiB in {time.time() - t0:.0f}s")

    # Key-format check: diffusers ZImageTransformer2DModel keys are
    # unprefixed ("layers.0...", "x_embedder...", "all_final_layer...").
    # ComfyUI-style exports may carry one uniform prefix; strip it.
    from safetensors import safe_open
    with safe_open(dst, framework="pt") as f:
        keys = list(f.keys())
    print(f"ALT_KEYS: {len(keys)} | first: {keys[0] if keys else '-'}")
    prefix = ""
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if keys and all(k.startswith(p) for k in keys):
            prefix = p
            break
    bare = [k[len(prefix):] for k in keys] if prefix else keys
    comfyui = any(".attention.qkv." in k for k in bare) or any(
        k.startswith(("x_embedder.", "final_layer.")) for k in bare
    )
    fixed = dst
    if prefix or comfyui:
        from safetensors.torch import load_file, save_file
        sd = load_file(dst)
        if prefix:
            sd = {k[len(prefix):]: v for k, v in sd.items()}
            print(f"ALT_KEYS_PREFIX_STRIPPED: {prefix}")
        if comfyui:
            sd = _convert_comfyui_sd(sd)
            print(f"ALT_KEYS_COMFYUI_CONVERTED: {len(sd)} keys")
        fixed = "/tmp/alt_transformer_fixed.safetensors"
        save_file(sd, fixed, metadata={"format": "pt"})
    elif not any(
        k.startswith(("layers.", "x_embedder.", "all_final_layer."))
        for k in keys
    ):
        raise RuntimeError(f"unrecognised transformer key format: {keys[:3]}")

    from huggingface_hub import snapshot_download
    snap = snapshot_download(
        repo,
        max_workers=2,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "vae/*",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors.index.json",
        ],
    )
    # Completeness check: the alt file must cover every tensor the
    # base transformer defines. A shortfall leaves the missing
    # parameters on the meta device, which only explodes later at
    # pipe.to("cuda") with a cryptic NotImplementedError (seen live
    # 2026-12-04) -- fail here instead, with the missing names.
    index_path = (
        Path(snap)
        / "transformer"
        / "diffusion_pytorch_model.safetensors.index.json"
    )
    if index_path.is_file():
        expected = set(
            json.loads(index_path.read_text()).get("weight_map", {}).keys()
        )
        with safe_open(fixed, framework="pt") as f:
            have = set(f.keys())
        missing = sorted(expected - have)
        extra = sorted(have - expected)
        print(
            f"ALT_KEY_COVERAGE: expected {len(expected)}, have {len(have)}, "
            f"missing {len(missing)}, extra {len(extra)}"
        )
        if missing:
            raise RuntimeError(
                f"alt transformer is missing {len(missing)} tensors, "
                f"first: {missing[:8]}"
            )
        if extra:
            print(f"ALT_KEY_EXTRA (ignored): {extra[:8]}")
    asm = Path("/tmp/assembled_model")
    if asm.exists():
        shutil.rmtree(asm)
    shutil.copytree(snap, asm)
    # The base repo's shard index was fetched only for the coverage
    # check above. If it stays in the assembled tree, diffusers looks
    # for the base model's sharded files instead of our single file
    # (FileNotFoundError, seen live 2026-12-04) -- remove it.
    stale_index = (
        asm / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    )
    if stale_index.is_file():
        stale_index.unlink()
    target = asm / "transformer" / "diffusion_pytorch_model.safetensors"
    shutil.copy(fixed, target)
    print(f"ALT_MODEL_ASSEMBLED: {asm}")
    return str(asm)


def main():
    import torch
    from diffusers import ZImagePipeline
    from PIL import ImageStat, PngImagePlugin

    phase = (os.environ.get("PHASE") or "smoke").strip().lower()
    repo = os.environ.get("MODEL_REPO") or MODEL_REPO_DEFAULT
    steps = _env_int("STEPS", 9)
    guidance = 0.0

    tg_token = (os.environ.get("BOT_TOKEN") or "").strip()
    tg_chat = (os.environ.get("CHAT_ID") or "").strip()
    print("TG_SECRET_PROBE:", "ok" if (tg_token and tg_chat) else "missing")
    print("PHASE:", phase)
    try:
        import diffusers as _d, transformers as _t, huggingface_hub as _h
        print(f"VERSIONS: diffusers {_d.__version__} | transformers {_t.__version__} | hub {_h.__version__}")
    except Exception:
        print("VERSIONS: unavailable")

    # Job list: PROMPTS_JSON pairs with seeds by index; otherwise the
    # single PROMPT is rendered once per seed.
    prompts = []
    raw_list = os.environ.get("PROMPTS_JSON") or ""
    if raw_list.strip():
        try:
            prompts = [str(p) for p in json.loads(raw_list) if str(p).strip()]
        except Exception:
            print("PROMPTS_JSON: parse failed, falling back to PROMPT")
    if not prompts:
        single = os.environ.get("PROMPT") or (SMOKE_PROMPT if phase == "smoke" else "")
        prompts = [single] if single.strip() else []

    seeds_raw = (os.environ.get("SEEDS") or "").strip()
    seeds = []
    if seeds_raw.lower().startswith("random"):
        # SEEDS=random    -> one random seed per prompt
        # SEEDS=random:N  -> N random seeds
        import random as _random
        _count = None
        if ":" in seeds_raw:
            try:
                _count = int(seeds_raw.split(":", 1)[1])
            except ValueError:
                _count = None
        if _count is None:
            _count = len(prompts) if len(prompts) > 1 else 1
        _rng = _random.SystemRandom()
        seeds = [_rng.randrange(1, 2**31 - 1) for _ in range(max(1, _count))]
        print(f"SEEDS: random x{len(seeds)} -> {seeds}")
    else:
        for part in seeds_raw.split(","):
            part = part.strip()
            if part:
                try:
                    seeds.append(int(part))
                except ValueError:
                    pass

    if phase == "smoke":
        width, height = 512, 768
        seeds = seeds[:1] or [1001]
        prompts = prompts[:1]
    else:
        width = _env_int("WIDTH", 768)
        height = _env_int("HEIGHT", 1024)
        if not seeds:
            seeds = [1001, 1002, 1003]

    if not prompts:
        print("NO_JOBS: no prompt configured")
        return

    if len(prompts) == 1 and len(seeds) > 1:
        jobs = [(prompts[0], s) for s in seeds]
    else:
        jobs = [
            (p, seeds[i] if i < len(seeds) else 1001 + i)
            for i, p in enumerate(prompts)
        ]
    print(f"JOBS: {len(jobs)} | SIZE: {width}x{height}")

    # Load the pipeline once (with one retry, as in the Modal port).
    pipe = None
    last_err = None
    for attempt in (1, 2):
        try:
            # Baked-image mode: if the weights were baked into the image
            # (Dockerfile.baked), load from the local directory and skip
            # the Hugging Face download entirely. Otherwise fall back to
            # downloading MODEL_REPO (the pre-download separates the
            # download phase from the load phase in tracebacks: every
            # early Salad failure died mid-"Fetching 18 files").
            local_dir = (
                os.environ.get("MODEL_LOCAL_DIR") or "/models/zimage-turbo"
            ).strip()
            src = repo
            alt_url = (os.environ.get("ALT_TRANSFORMER_URL") or "").strip()
            if alt_url:
                src = _prepare_alt_model(repo, alt_url)
            elif local_dir and Path(local_dir).is_dir() and any(Path(local_dir).iterdir()):
                src = local_dir
                print(f"LOCAL_MODEL: {local_dir}")
            else:
                t0 = time.time()
                from huggingface_hub import snapshot_download
                snapshot_download(repo, max_workers=2)
                print(f"SNAPSHOT_OK: {repo} in {time.time() - t0:.0f}s")
            t0 = time.time()
            pipe = ZImagePipeline.from_pretrained(
                src,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            print(f"LOAD_OK: {src} in {time.time() - t0:.0f}s")
            _apply_loras(pipe)
            last_err = None
            break
        except Exception as e:
            last_err = e
            print(f"LOAD_RETRY attempt {attempt} failed: {type(e).__name__}")
            # Full traceback: without this, Salad logs show only the
            # outer RuntimeError and the failing frame is lost (this is
            # why runs 1 and 3 never revealed where the TypeError came from).
            traceback.print_exc()
            _telegram_text(
                tg_token, tg_chat,
                f"LOAD_RETRY attempt {attempt} traceback:\n" + traceback.format_exc(),
            )
            time.sleep(20)
    if pipe is None:
        raise RuntimeError(f"load failed twice for {repo}: {last_err}")

    pipe.to("cuda")
    print("OFFLOAD_MODE: none")
    try:
        print("VRAM_TOTAL_GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
        print("GPU_NAME:", torch.cuda.get_device_name(0))
    except Exception:
        pass
    try:
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        print("VAE_TILING: on")
    except Exception:
        print("VAE_TILING: unavailable")

    out_dir = Path("/tmp/zimage_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for prompt_text, seed in jobs:
        t0 = time.time()
        gen = torch.Generator("cuda").manual_seed(seed)
        kwargs = dict(
            prompt=prompt_text,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        )

        def _latent_probe(pipe_obj, step_idx, timestep, cb_kwargs, _steps=steps):
            try:
                if step_idx == _steps - 1 and "latents" in cb_kwargs:
                    lat = cb_kwargs["latents"]
                    print(
                        "LATENT_FINAL: finite="
                        f"{bool(torch.isfinite(lat).all())} "
                        f"absmax={float(lat.abs().max()):.2f}"
                    )
            except Exception:
                pass
            return cb_kwargs

        kwargs["callback_on_step_end"] = _latent_probe
        img = pipe(**kwargs).images[0]
        elapsed = time.time() - t0

        try:
            st = ImageStat.Stat(img.convert("L"))
            mean, std = float(st.mean[0]), float(st.stddev[0])
            print(f"IMG_STATS: mean={mean:.1f} std={std:.1f}")
        except Exception:
            mean, std = -1.0, -1.0

        try:
            print("VRAM_PEAK_GB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))
        except Exception:
            pass

        name = f"zimg_turbo_seed{seed}.png"
        path = out_dir / name
        meta = PngImagePlugin.PngInfo()
        meta.add_text("prompt", prompt_text)
        meta.add_text("seed", str(seed))
        meta.add_text("model", repo)
        meta.add_text("steps", str(steps))
        meta.add_text("guidance", str(guidance))
        img.save(path, pnginfo=meta)
        print(f"SAVED: {name} elapsed={elapsed:.0f}s")

        caption = (
            f"{'SMOKE ' if phase == 'smoke' else ''}"
            f"Z-Image turbo (Salad) | seed {seed} | "
            f"{steps} steps | {elapsed:.0f}s"
        )
        sent = _telegram_send(tg_token, tg_chat, path, caption)
        results.append({"file": name, "seed": seed, "telegram": sent})

    print("DONE:", [r["file"] for r in results])


if __name__ == "__main__":
    fatal = False
    try:
        main()
    except Exception:
        fatal = True
        print("FATAL:")
        traceback.print_exc()
        _telegram_text(
            (os.environ.get("BOT_TOKEN") or "").strip(),
            (os.environ.get("CHAT_ID") or "").strip(),
            "FATAL traceback:\n" + traceback.format_exc(),
        )
    if os.environ.get("EXIT_AFTER_DONE") == "1":
        raise SystemExit(0)
    # Self-stop: _salad_self_stop() holds this process alive until the
    # group is confirmed stopped (v5; exiting on the 202 alone let
    # Salad restart the container and run an extra cycle). On True the
    # group is already stopped, so exiting cannot restart anything.
    if _salad_self_stop():
        print("SELF_STOP_OK: exiting")
        raise SystemExit(0)
    _telegram_text(
        (os.environ.get("BOT_TOKEN") or "").strip(),
        (os.environ.get("CHAT_ID") or "").strip(),
        ("FATAL run" if fatal else "DONE")
        + ": self-stop unavailable/failed - stop the Salad container "
        "group manually to end billing.",
    )
    print("DONE_SLEEP: work finished; stop the container group to end billing")
    while True:
        time.sleep(3600)
