#!/usr/bin/env python3
"""ComfyUI relay: token auth, job queue, ack-delete, TTL cleanup.
Stdlib only. ComfyUI stays on 127.0.0.1:6006, relay exposes [::]:6008 dual-stack
(SaladCloud gateway is IPv6-only; dual-stack also serves IPv4 on AutoDL).
"""
import copy, json, mimetypes, os, re, secrets, shutil, socket, subprocess, threading, time, urllib.request, urllib.error, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RELAY_DATA_DIR", BASE / "data"))
JOBS_DIR = DATA / "jobs"
CONFIG_PATH = Path(os.environ.get("RELAY_CONFIG", BASE / "config.json"))
COMFY = os.environ.get("COMFYUI_URL", "http://127.0.0.1:6006").rstrip("/")
COMFY_DIR = Path(os.environ.get("COMFYUI_DIR", "/root/ComfyUI"))
PORT = int(os.environ.get("RELAY_PORT", "6008"))
TTL = int(os.environ.get("RELAY_TTL_SECONDS", "7200"))
JOB_TIMEOUT = int(os.environ.get("RELAY_JOB_TIMEOUT", "3600"))

MODELS = {
    "klein":   {"kind": "image", "max_files": 4, "desc": "FLUX.2 Klein 9B 多图参考生图（自然感最好）",
                "files": ["diffusion_models/flux/flux-2-klein-9b-fp8.safetensors",
                          "text_encoders/qwen_3_8b_fp8mixed.safetensors", "vae/flux2-vae.safetensors"]},
    "qwen21":  {"kind": "image", "max_files": 4, "desc": "Qwen-Image-2.1 参考生图（脸最像、快）",
                "files": ["diffusion_models/qwen/qwen_image_2.1_bf16.safetensors",
                          "text_encoders/qwen3vl_8b_bf16.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors"]},
    "qwen2511": {"kind": "image", "max_files": 4, "desc": "Qwen-Image-Edit-2511（质量档，慢；4 图自动拼图进第 3 槽）",
                "files": ["diffusion_models/qwen/qwen_image_edit_2511_fp8_e4m3fn.safetensors",
                          "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "vae/qwen_image_vae.safetensors"]},
    "u06":     {"kind": "video", "max_files": 9, "desc": "MiniMax H3 U06 V9 参考生视频（主力）",
                "files": ["diffusion_models/minimax/Minimax-h3_Singularity_ref2va_v1.3_int8.safetensors",
                          "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                          "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                          "vae/minimax_h3_audio_vae_fp32.safetensors"]},
    "ltx":     {"kind": "video", "max_files": 1, "desc": "LTX-2.5 首帧生视频（预览/补镜）",
                "files": ["diffusion_models/Ltx/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                          "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                          "vae/ltx-2.5-video-vae-bf16.safetensors", "vae/ltx-2.5-audio-vae-bf16.safetensors",
                          "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]},
}

def load_token():
    if os.environ.get("RELAY_TOKEN"):
        return os.environ["RELAY_TOKEN"]
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text())["token"]
    token = secrets.token_urlsafe(32)
    CONFIG_PATH.write_text(json.dumps({"token": token}, indent=2))
    os.chmod(CONFIG_PATH, 0o600)
    return token

TOKEN = load_token()
LOCK = threading.Lock()
JOBS = {}

def save_jobs():
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATA / "jobs.json.tmp"
    tmp.write_text(json.dumps(JOBS, ensure_ascii=False, indent=1))
    tmp.replace(DATA / "jobs.json")

def load_jobs():
    p = DATA / "jobs.json"
    if p.exists():
        try:
            JOBS.update(json.loads(p.read_text()))
        except Exception:
            pass
    for j in JOBS.values():
        if j["status"] in ("queued", "running"):
            j["status"] = "failed"
            j["error"] = "service restarted during execution"
    save_jobs()

def gpu_info():
    if False:  # Salad containers have no /dev/nvidia0; trust nvidia-smi
        return {"available": False, "status": "no_gpu"}
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        name = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
        return {"available": bool(name), "status": "ok" if name else "no_gpu", "name": name}
    except Exception as e:
        return {"available": False, "status": "no_gpu", "error": str(e)}

def comfy_req(path, data=None, timeout=30):
    req = urllib.request.Request(COMFY + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")

def model_availability():
    out = {}
    for name, m in MODELS.items():
        missing = [f for f in m["files"] if not (COMFY_DIR / "models" / f).exists()]
        out[name] = {"kind": m["kind"], "max_files": m["max_files"], "desc": m["desc"],
                     "available": not missing, "missing": missing}
    return out

# ---------- workflow adaptation ----------
def load_wf(model):
    return json.loads((BASE / "workflows" / f"{model}.json").read_text())

def aspect(w, h):
    opts = [(16,9,"16:9 (Widescreen)"),(9,16,"9:16 (Portrait)"),(1,1,"1:1 (Square)"),
            (4,3,"4:3 (Standard)"),(3,4,"3:4 (Portrait)"),(21,9,"21:9 (Ultrawide)")]
    r = w / h
    return min(opts, key=lambda o: abs(o[0]/o[1] - r))[2]

def build_workflow(job, input_names):
    model, p = job["model"], job["params"]
    wf = load_wf(model)
    prompt, neg = p["prompt"], p.get("negative_prompt") or ""
    seed = p.get("seed") if p.get("seed") is not None else secrets.randbelow(2**31)
    w, h = p.get("width"), p.get("height")
    prefix = f"relay_{job['id']}"
    n = len(input_names)
    if model == "klein":
        wf["4"]["inputs"]["text"] = prompt
        wf["5"]["inputs"]["text"] = neg
        wf["63"]["inputs"]["noise_seed"] = seed
        for i in range(4):
            if i < n:
                wf[f"1{i}"]["inputs"]["image"] = input_names[i]
            else:
                for pre in "12345":
                    wf.pop(f"{pre}{i}", None)
        wf["64"]["inputs"]["positive"] = [f"4{n-1}", 0]
        wf["64"]["inputs"]["negative"] = [f"5{n-1}", 0]
        if w and h:
            for nid in ("60", "61"):
                wf[nid]["inputs"]["width"], wf[nid]["inputs"]["height"] = w, h
        wf["67"]["inputs"]["filename_prefix"] = prefix
    elif model == "qwen21":
        enc = wf["4"]["inputs"]
        enc["prompt"], enc["negative_prompt"] = prompt, neg
        for k in list(enc):
            if k.startswith("images."):
                del enc[k]
        for i in range(4):
            if i < n:
                wf[f"1{i}"]["inputs"]["image"] = input_names[i]
                enc[f"images.image_{i+1}"] = [f"1{i}", 0]
            else:
                wf.pop(f"1{i}", None)
        if w and h:
            enc["resolution"] = max(w, h)
        wf["7"]["inputs"]["noise_seed"] = seed
        wf["9"]["inputs"]["filename_prefix"] = prefix
    elif model == "qwen2511":
        names = list(input_names)
        if n == 4:  # collage last two into slot 3 (done by caller, names[2] is collage)
            names = names[:3]
        for nid in ("6", "7"):
            wf[nid]["inputs"]["prompt"] = prompt if nid == "6" else neg
            for i in range(3):
                key = f"image{i+1}"
                if i < len(names):
                    wf[nid]["inputs"][key] = [f"1{i}", 0]
                else:
                    wf[nid]["inputs"].pop(key, None)
        for i in range(3):
            if i < len(names):
                wf[f"1{i}"]["inputs"]["image"] = names[i]
            else:
                wf.pop(f"1{i}", None)
        if w and h:
            wf["13"]["inputs"]["width"], wf["13"]["inputs"]["height"] = w, h
        wf["14"]["inputs"]["seed"] = seed
        wf["16"]["inputs"]["filename_prefix"] = prefix
    elif model == "u06":
        node = wf["3892"]["inputs"]
        node["prompt"] = prompt
        if p.get("duration"):
            node["seconds"] = p["duration"]
        if w and h:
            node["aspect_ratio"] = aspect(w, h)
            node["megapixels"] = round(min(1.2, max(0.3, w * h / 1e6)), 2)
        for i in range(9):
            node[f"ref_image_{i}"] = input_names[i] if i < n else "zealman-blank-image.png"
        wf["3978"]["inputs"]["noise_seed"] = seed
        wf["732"]["inputs"]["filename_prefix"] = prefix
    elif model == "ltx":
        wf["395"]["inputs"]["image"] = input_names[0]
        wf["409"]["inputs"]["value"] = prompt
        if neg:
            wf["419"]["inputs"]["text"] = neg
        wf["423"]["inputs"]["noise_seed"] = seed
        wf["442"]["inputs"]["noise_seed"] = seed
        if p.get("duration"):
            wf["413"]["inputs"]["value"] = int(p["duration"])
        if w and h:
            wf["403"]["inputs"]["aspect_ratio"] = aspect(w, h)
            wf["403"]["inputs"]["megapixels"] = round(min(2.0, max(0.3, w * h / 1e6)), 2)
        wf["452"]["inputs"]["filename_prefix"] = f"video/{prefix}"
    return wf

def make_collage(a, b, dest):
    from PIL import Image
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = max(ia.height, ib.height)
    ia = ia.resize((int(ia.width * h / ia.height), h))
    ib = ib.resize((int(ib.width * h / ib.height), h))
    out = Image.new("RGB", (ia.width + ib.width, h))
    out.paste(ia, (0, 0)); out.paste(ib, (ia.width, 0))
    out.save(dest)

# ---------- job execution ----------
def run_job(job):
    jid = job["id"]
    with LOCK:
        job["status"], job["stage"] = "running", "preparing"
        save_jobs()
    try:
        if not gpu_info()["available"]:
            raise RuntimeError("no_gpu: instance has no GPU (no-card mode); job not submitted")
        avail = model_availability()[job["model"]]
        if not avail["available"]:
            raise RuntimeError(f"model files missing: {avail['missing']}")
        up_dir = JOBS_DIR / jid / "uploads"
        uploads = sorted(up_dir.iterdir())
        input_names = []
        comfy_input = COMFY_DIR / "input"
        comfy_input.mkdir(parents=True, exist_ok=True)
        files = list(uploads)
        if job["model"] == "qwen2511" and len(files) == 4:
            collage = up_dir / "collage.png"
            make_collage(files[2], files[3], collage)
            files = files[:2] + [collage]
        for i, f in enumerate(files):
            name = f"relay_{jid}_{i}{f.suffix.lower() or '.png'}"
            shutil.copyfile(f, comfy_input / name)
            input_names.append(name)
        with LOCK:
            job["input_copies"] = input_names
            job["stage"] = "submitting"
            save_jobs()
        wf = build_workflow(job, input_names)
        resp = comfy_req("/prompt", {"prompt": wf, "client_id": f"relay-{jid}"}, timeout=60)
        pid = resp["prompt_id"]
        with LOCK:
            job["prompt_id"], job["stage"] = pid, "generating"
            save_jobs()
        deadline = time.time() + JOB_TIMEOUT
        while time.time() < deadline:
            if job.get("cancelled"):
                raise RuntimeError("cancelled")
            hist = comfy_req(f"/history/{pid}", timeout=30)
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError("comfyui error: " + json.dumps(st)[:800])
                results = []
                for out in entry.get("outputs", {}).values():
                    for key in ("images", "videos", "gifs"):
                        for im in out.get(key, []):
                            rel = Path(im.get("subfolder", "")) / im["filename"]
                            full = COMFY_DIR / "output" / rel
                            if full.exists():
                                results.append({"name": im["filename"],
                                                "path": str(rel), "size": full.stat().st_size})
                if not results:
                    raise RuntimeError("comfyui finished without output files")
                with LOCK:
                    job["status"], job["stage"] = "done", "done"
                    job["results"], job["finished_at"] = results, time.time()
                    save_jobs()
                return
            time.sleep(2)
        raise RuntimeError("job timeout")
    except Exception as e:
        with LOCK:
            if job["status"] != "deleted":
                job["status"], job["stage"] = "failed", "failed"
                job["error"], job["finished_at"] = str(e), time.time()
                save_jobs()

def worker():
    while True:
        job = None
        with LOCK:
            for j in sorted(JOBS.values(), key=lambda x: x["created_at"]):
                if j["status"] == "queued":
                    job = j
                    break
        if job:
            run_job(job)
        else:
            time.sleep(1)

def delete_job(job, reason):
    """Delete uploads, comfy input copies, outputs, history. Returns manifest."""
    jid, deleted = job["id"], []
    up_dir = JOBS_DIR / jid
    if up_dir.exists():
        for f in sorted(up_dir.rglob("*")):
            if f.is_file():
                deleted.append(str(f))
        shutil.rmtree(up_dir, ignore_errors=True)
    for name in job.get("input_copies", []):
        p = COMFY_DIR / "input" / name
        if p.exists():
            p.unlink(); deleted.append(str(p))
    for p in (COMFY_DIR / "input").glob(f"relay_{jid}_*"):
        p.unlink(); deleted.append(str(p))
    for r in job.get("results", []):
        p = COMFY_DIR / "output" / r["path"]
        if p.exists():
            p.unlink(); deleted.append(str(p))
    for p in (COMFY_DIR / "output").rglob(f"relay_{jid}*"):
        if p.is_file():
            p.unlink(); deleted.append(str(p))
    if job.get("prompt_id"):
        try:
            comfy_req("/history", {"delete": [job["prompt_id"]]}, timeout=10)
            deleted.append(f"comfyui history {job['prompt_id']}")
        except Exception:
            pass
    with LOCK:
        job.update({"status": "deleted", "stage": reason, "results": [],
                    "input_copies": [], "params": {}, "deleted_at": time.time()})
        save_jobs()
    return deleted

def sweeper():
    while True:
        now = time.time()
        with LOCK:
            expired = [j for j in JOBS.values()
                       if j["status"] in ("done", "failed")
                       and now - j.get("finished_at", j["created_at"]) > TTL]
        for j in expired:
            delete_job(j, "ttl_expired")
        time.sleep(60)

# ---------- HTTP ----------
def parse_multipart(body, content_type):
    m = re.search(r"boundary=(.+)$", content_type)
    if not m:
        raise ValueError("missing multipart boundary")
    boundary = m.group(1).strip().strip('"').encode()
    fields, files = {}, []
    for part in body.split(b"--" + boundary):
        if part in (b"", b"--", b"--\r\n", b"\r\n"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if part.endswith(b"--"):
            part = part[:-2].rstrip(b"\r\n")
        head, _, data = part.partition(b"\r\n\r\n")
        disp = head.decode("utf-8", "replace")
        name_m = re.search(r'name="([^"]+)"', disp)
        if not name_m:
            continue
        name = name_m.group(1)
        file_m = re.search(r'filename="([^"]*)"', disp)
        if file_m and file_m.group(1):
            files.append((name, Path(file_m.group(1)).name, data))
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, fmt, *args):
        print(f"{time.strftime('%H:%M:%S')} {self.address_string()} {fmt % args}", flush=True)
    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def authed(self):
        return self.headers.get("Authorization", "") == f"Bearer {TOKEN}"
    def read_body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))
    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/v1/health":
            try:
                comfy_req("/system_stats", timeout=5)
                comfy = "ok"
            except Exception:
                comfy = "unreachable"
            models = model_availability()
            ready = comfy == "ok" and any(m["available"] for m in models.values())
            return self.send_json(200 if ready else 503,
                {"status": "ok" if ready else "not_ready", "comfyui": comfy,
                 "gpu": gpu_info(), "models": models, "ttl_seconds": TTL})
        if not self.authed():
            return self.send_json(401, {"error": "unauthorized"})
        if path == "/v1/models":
            return self.send_json(200, {"models": model_availability()})
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]+)", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self.send_json(404, {"error": "job not found"})
            return self.send_json(200, public_job(job))
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]+)/files/(.+)", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job or job["status"] != "done":
                return self.send_json(404, {"error": "job or file not found"})
            name = Path(m.group(2)).name
            rec = next((r for r in job["results"] if r["name"] == name), None)
            if not rec:
                return self.send_json(404, {"error": "file not found"})
            full = COMFY_DIR / "output" / rec["path"]
            if not full.exists():
                return self.send_json(410, {"error": "file already deleted"})
            data_len = full.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(data_len))
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            with open(full, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1024 * 256)
            return
        return self.send_json(404, {"error": "not found"})
    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        if not self.authed():
            return self.send_json(401, {"error": "unauthorized"})
        if path == "/v1/jobs":
            return self.create_job()
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]+)/ack", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self.send_json(404, {"error": "job not found"})
            if job["status"] == "deleted":
                return self.send_json(200, {"job_id": job["id"], "status": "deleted", "deleted_files": []})
            deleted = delete_job(job, "ack")
            return self.send_json(200, {"job_id": job["id"], "status": "deleted",
                                        "deleted_files": deleted})
        return self.send_json(404, {"error": "not found"})
    def do_DELETE(self):
        path = unquote(urlparse(self.path).path)
        if not self.authed():
            return self.send_json(401, {"error": "unauthorized"})
        m = re.fullmatch(r"/v1/jobs/([0-9a-f]+)", path)
        if not m:
            return self.send_json(404, {"error": "not found"})
        job = JOBS.get(m.group(1))
        if not job:
            return self.send_json(404, {"error": "job not found"})
        if job["status"] == "running":
            job["cancelled"] = True
            try:
                comfy_req("/interrupt", {}, timeout=10)
            except Exception:
                pass
            time.sleep(1)
        deleted = delete_job(job, "deleted_by_client")
        return self.send_json(200, {"job_id": job["id"], "status": "deleted",
                                    "deleted_files": deleted})
    def create_job(self):
        try:
            fields, files = parse_multipart(self.read_body(),
                                            self.headers.get("Content-Type", ""))
        except Exception as e:
            return self.send_json(400, {"error": f"bad multipart: {e}"})
        model = fields.get("model", "")
        if model not in MODELS:
            return self.send_json(400, {"error": f"model must be one of {list(MODELS)}"})
        if not fields.get("prompt"):
            return self.send_json(400, {"error": "prompt is required"})
        imgs = [f for f in files if f[0] in ("files", "files[]", "file")]
        if not imgs:
            return self.send_json(400, {"error": "at least one reference file is required (field: files)"})
        if len(imgs) > MODELS[model]["max_files"]:
            return self.send_json(400, {"error": f"{model} accepts at most {MODELS[model]['max_files']} files"})
        def num(key, cast):
            v = fields.get(key)
            return cast(v) if v not in (None, "") else None
        try:
            params = {"prompt": fields["prompt"],
                      "negative_prompt": fields.get("negative_prompt", ""),
                      "seed": num("seed", int), "width": num("width", int),
                      "height": num("height", int), "duration": num("duration", float)}
        except ValueError:
            return self.send_json(400, {"error": "seed/width/height must be integers, duration a number"})
        jid = uuid.uuid4().hex[:16]
        up_dir = JOBS_DIR / jid / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        for i, (_, fname, data) in enumerate(imgs):
            suffix = Path(fname).suffix.lower() or ".png"
            (up_dir / f"{i:02d}{suffix}").write_bytes(data)
        job = {"id": jid, "model": model, "params": params, "status": "queued",
               "stage": "queued", "results": [], "input_copies": [],
               "created_at": time.time()}
        with LOCK:
            JOBS[jid] = job
            save_jobs()
        return self.send_json(201, {"job_id": jid, "status": "queued", "model": model})

def public_job(job):
    return {"job_id": job["id"], "model": job["model"], "status": job["status"],
            "stage": job.get("stage"), "error": job.get("error"),
            "results": [{"name": r["name"], "size": r["size"],
                         "download": f"/v1/jobs/{job['id']}/files/{r['name']}"}
                        for r in job.get("results", [])],
            "created_at": job["created_at"], "finished_at": job.get("finished_at")}


class DualStackHTTPServer(ThreadingHTTPServer):
    """Bind IPv6 :: with V6ONLY=0 so one socket serves IPv4 and IPv6.
    SaladCloud Container Gateway reaches the container over IPv6 only."""
    address_family = socket.AF_INET6
    daemon_threads = True
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

if __name__ == "__main__":
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    load_jobs()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=sweeper, daemon=True).start()
    bind = os.environ.get("RELAY_BIND", "::")
    try:
        server = DualStackHTTPServer((bind, PORT), Handler)
    except OSError as e:
        print(f"dual-stack bind {bind}:{PORT} failed ({e}), falling back to 0.0.0.0", flush=True)
        server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
        bind = "0.0.0.0"
    print(f"relay listening [{bind}]:{PORT} dual-stack, comfy={COMFY}, ttl={TTL}s", flush=True)
    server.serve_forever()
