#!/usr/bin/env python3
"""Autonomous Sovereign Native Verification & Training Runner for Google Colab CUDA GPUs.

Environment overrides (all optional):
  SCAR_REPO_URL   (default: https://github.com/byte-od/mixture-of-scars.git)
  SCAR_BRANCH     (default: main)
  SCAR_OUT_DIR    (default: /content/scar_lean_runs)
  SCAR_TMP_DIR    (default: /content/scar_tmp)
  SCAR_SKIP_TRAIN (default: 0; set 1 to run only the 4 verification suites)
  SCAR_D_MODEL    (default: 512)
  SCAR_CYCLES     (default: 2)
  SCAR_MAX_STEPS  (default: 8000)
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile

REPO_URL = os.environ.get("SCAR_REPO_URL", "https://github.com/byte-od/mixture-of-scars.git")
BRANCH = os.environ.get("SCAR_BRANCH", "main")
OUT_DIR = os.environ.get("SCAR_OUT_DIR", "/content/scar_lean_runs")
TMP_DIR = os.environ.get("SCAR_TMP_DIR", "/content/scar_tmp")
REPO_DIR = "/content/scar-cache"
SKIP_TRAIN = os.environ.get("SCAR_SKIP_TRAIN", "0") == "1"
D_MODEL = int(os.environ.get("SCAR_D_MODEL", "512"))
NUM_CYCLES = int(os.environ.get("SCAR_CYCLES", "2"))
MAX_STEPS = int(os.environ.get("SCAR_MAX_STEPS", "8000"))

LOG_PATH = os.path.join(OUT_DIR, "train.log")
STATUS_PATH = os.path.join(OUT_DIR, "STATUS.json")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)
if os.path.exists(STATUS_PATH):
    os.remove(STATUS_PATH)

log_fh = open(LOG_PATH, "w", encoding="utf-8", errors="replace", buffering=1)


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    log_fh.write(line + "\n")
    log_fh.flush()


def sh(cmd, cwd=None, env=None, allow_fail=False):
    log(">>> " + " ".join(cmd))
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    out_lines = []
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fh.write(line)
        log_fh.flush()
        out_lines.append(line)
    rc = p.wait()
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"Command failed (exit={rc}): {' '.join(cmd)}")
    return rc, "".join(out_lines)


def write_status(data):
    tmp_p = STATUS_PATH + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_p, STATUS_PATH)


def download_stream(url, dst_path, cap_bytes=0):
    req = urllib.request.Request(url, headers={"User-Agent": "ScarLeanColab/1.0"})
    total = 0
    last_rep = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(dst_path, "wb") as f:
        while True:
            want = 1024 * 1024 if cap_bytes <= 0 else min(1024 * 1024, cap_bytes - total)
            if want <= 0:
                break
            buf = r.read(want)
            if not buf:
                break
            f.write(buf)
            total += len(buf)
            if total - last_rep >= 32 * 1024 * 1024:
                log(f"  ... downloaded {total / (1024 * 1024):.1f} MiB")
                last_rep = total
    return total


def truncate_at_newline(path, cap_bytes):
    if cap_bytes <= 0 or os.path.getsize(path) <= cap_bytes:
        return
    with open(path, "r+b") as f:
        f.truncate(cap_bytes)
        sz = cap_bytes
        win = min(sz, 65536)
        f.seek(sz - win)
        nl = f.read(win).rfind(b"\n")
        if nl > 0:
            f.truncate(sz - win + nl + 1)


def main():
    t0_all = time.time()
    write_status({"status": "RUNNING", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")})

    q = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip().splitlines()[0]
    gpu_name, mib_s, cc_s, drv_s = [x.strip() for x in q.split(",")]
    vram_gib = float(mib_s) / 1024.0
    target_sm = int(cc_s.replace(".", ""))

    nvcc_ver = subprocess.check_output(
        ["nvcc", "--version"], text=True, encoding="utf-8", errors="replace"
    ).strip()
    arches_raw = subprocess.check_output(
        ["nvcc", "--list-gpu-arch"], text=True, encoding="utf-8", errors="replace"
    )
    supported = sorted({int(m.group(1)) for m in re.finditer(r"compute_(\d+)", arches_raw)})
    if target_sm in supported:
        arch_flags = f"-gencode arch=compute_{target_sm},code=sm_{target_sm}"
    else:
        cands = [a for a in supported if a <= target_sm]
        best = max(cands) if cands else max(supported)
        arch_flags = f"-gencode arch=compute_{best},code=compute_{best}"

    cc = "clang" if shutil.which("clang") else ("gcc" if shutil.which("gcc") else "")
    if not cc:
        raise RuntimeError("No clang/gcc compiler found")

    log(f"GPU: {gpu_name} | VRAM: {vram_gib:.2f} GiB | CC: sm_{target_sm} | Driver: {drv_s}")
    log(f"NVCC: {nvcc_ver.splitlines()[-1]} | Supported={supported} | ArchFlags='{arch_flags}' | CC={cc}")

    git_env = os.environ.copy()
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    git_env["GIT_LFS_SKIP_SMUDGE"] = "1"
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO_DIR], env=git_env)
    head_sha = subprocess.check_output(
        ["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()
    log(f"Cloned HEAD: {head_sha}")

    native_dir = os.path.join(REPO_DIR, "native")
    build_dir = os.path.join(native_dir, "build")
    sh(["make", "-C", native_dir, "clean"])
    sh(["make", "-C", native_dir, "-j4", f"CC={cc}", "c99"])
    sh(["make", "-C", native_dir, "-j8", f"CC={cc}", f"CUDA_ARCH_FLAGS={arch_flags}", "cuda"])

    forbidden = ("libtorch", "libc10", "libpython", "libcublas", "libcusolver", "libcudnn")
    for art in ("libscar_codec.so", "libscar_titan_cuda.so", "scar_train", "scar_lean_cuda"):
        out = subprocess.check_output(
            ["ldd", os.path.join(build_dir, art)],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in out.splitlines():
            if any(f in line.lower() for f in forbidden):
                raise RuntimeError(f"Forbidden shared lib in {art}: {line}")

    gres = subprocess.run(
        [
            "grep", "-rnE",
            r"(\.backward\(|torch::|torch\.|autograd::|curand_normal|normal_distribution|\brandn\(|\berfc?f?\(|\bexpf?\(-)",
            os.path.join(native_dir, "include"),
            os.path.join(native_dir, "src"),
            os.path.join(native_dir, "tools"),
            os.path.join(native_dir, "tests"),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    if gres.returncode == 0:
        raise RuntimeError(f"Forbidden sovereignty token found:\n{gres.stdout}")
    if gres.returncode != 1:
        raise RuntimeError(f"Static sovereignty grep failed (rc={gres.returncode}): {gres.stderr}")
    mres = subprocess.run(
        [
            "grep", "-rnE",
            r"\b(ScarGhostArenaHeaderMirror|ScarGhostArenaHeader2|TestGhostArenaHdr|LocalGjHdr)\b",
            os.path.join(native_dir, "tests"),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    if mres.returncode == 0:
        raise RuntimeError(f"Duplicate GhostArena mirror struct found in tests/:\n{mres.stdout}")
    if mres.returncode != 1:
        raise RuntimeError(f"Anti-mirror grep failed (rc={mres.returncode}): {mres.stderr}")
    wres = subprocess.run(
        [
            "grep", "-rnE",
            r'(\bO_TRUNC\b|\bfopen\s*\([^,]+,\s*"[wa])',
            os.path.join(native_dir, "include"),
            os.path.join(native_dir, "src"),
            os.path.join(native_dir, "tools"),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    if wres.returncode == 0:
        raise RuntimeError(f"Non-atomic O_TRUNC or write-mode fopen() found in native/{{include,src,tools}}/:\n{wres.stdout}")
    if wres.returncode != 1:
        raise RuntimeError(f"Atomic-writer grep failed (rc={wres.returncode}): {wres.stderr}")
    log("Sovereignty ldd & static check: CLEAN")

    test_env = os.environ.copy()
    test_env["SCAR_TEST_TMPDIR"] = TMP_DIR
    test_env["SCAR_CUDA_VERBOSE_ERR"] = "1"
    sh(["stdbuf", "-oL", "-eL", os.path.join(build_dir, "test_c99_phase0")], cwd=native_dir, env=test_env)
    sh(["stdbuf", "-oL", "-eL", os.path.join(build_dir, "test_scar_lean_native")], cwd=native_dir, env=test_env)
    sh(["stdbuf", "-oL", "-eL", os.path.join(build_dir, "test_scar_scientific_adversarial")], cwd=native_dir, env=test_env)
    sh(["stdbuf", "-oL", "-eL", os.path.join(build_dir, "test_titan_cuda")], cwd=native_dir, env=test_env)

    for f in glob.glob(os.path.join(TMP_DIR, "scar_*")):
        try:
            if os.path.isdir(f):
                shutil.rmtree(f)
            else:
                os.remove(f)
        except OSError:
            pass

    if SKIP_TRAIN:
        total_sec = time.time() - t0_all
        write_status({"status": "SUCCESS", "head_sha": head_sha, "gpu_name": gpu_name, "total_sec": round(total_sec, 2)})
        log(f"VERIFICATION ONLY DONE in {total_sec:.2f}s")
        return

    cap_bytes = 128 * 1024 * 1024
    raw_txt = os.path.join(TMP_DIR, "corpus_128mb.txt")
    shard_out = os.path.join(OUT_DIR, "corpus_tinystories_train_128mb_L4096.scarshard")
    corpus_used = "tinystories_train"
    try:
        log("Streaming 128 MiB from TinyStoriesV2-GPT4-train.txt...")
        download_stream(
            "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
            raw_txt, cap_bytes=cap_bytes,
        )
        truncate_at_newline(raw_txt, cap_bytes)
    except Exception as exc:
        log(f"[WARN] TinyStories download failed ({exc}); falling back to enwik8...")
        corpus_used = "enwik8"
        zip_tmp = os.path.join(TMP_DIR, "enwik8.zip")
        download_stream("https://mattmahoney.net/dc/enwik8.zip", zip_tmp, cap_bytes=0)
        with zipfile.ZipFile(zip_tmp, "r") as zf:
            member = max((m for m in zf.infolist() if not m.is_dir()), key=lambda m: m.file_size)
            with zf.open(member, "r") as sf, open(raw_txt, "wb") as df:
                shutil.copyfileobj(sf, df)
        os.remove(zip_tmp)
        shard_out = os.path.join(OUT_DIR, "corpus_enwik8_100mb_L4096.scarshard")

    sh([os.path.join(build_dir, "scar-cli"), "pack-shard", raw_txt, shard_out, "--seq-len", "4096"])
    os.remove(raw_txt)
    sh([os.path.join(build_dir, "scar-cli"), "info", shard_out])

    batch = 32 if vram_gib >= 35.0 else (16 if vram_gib >= 20.0 else 8)
    probe_model = os.path.join(TMP_DIR, "probe.sfield.scar")
    probe_sps = None
    for try_b in (batch, max(4, (batch * 3) // 4), max(4, batch // 2)):
        log(f"Running 50-step timing & VRAM probe with batch={try_b}...")
        t_p0 = time.time()
        rc, _ = sh(
            [
                "stdbuf", "-oL", "-eL", os.path.join(build_dir, "scar_train"),
                "--lean", "--vernier-bits", "0", "--d-model", str(D_MODEL), "--cycles", str(NUM_CYCLES),
                "--base-rank", "8", "--scar-rank", "8", "--mos-rank", "4", "--mos-experts", "8", "--mos-topk", "1",
                "--batch-size", str(try_b), "--seq-len", "2048", "--steps", "50", "--log-every", "10",
                "--lr-e8", "0.020", "--lr-pole", "0.015", "--shard", shard_out, "--out", probe_model,
            ],
            env=test_env, allow_fail=True,
        )
        t_p_el = time.time() - t_p0
        for p_probe in (probe_model, probe_model[:-len(".sfield.scar")] + ".best.sfield.scar"):
            if os.path.exists(p_probe):
                os.remove(p_probe)
        if rc == 0:
            batch = try_b
            probe_sps = 50.0 / max(t_p_el, 1e-6)
            log(f"Probe OK at batch={batch}: 50 steps in {t_p_el:.2f}s ({probe_sps:.2f} steps/s)")
            break
        log(f"[WARN] Probe failed at batch={try_b} (rc={rc}), stepping down batch...")

    if probe_sps is None:
        raise RuntimeError("50-step timing probe failed at all batch sizes")

    if (float(MAX_STEPS) / probe_sps) <= 900.0:
        steps = MAX_STEPS
        log_every = 100
    else:
        steps = max(200, min(MAX_STEPS, int((10 * 60 * probe_sps) // 50) * 50))
        log_every = max(10, steps // 20)
    log(f"Selected schedule: batch={batch}, steps={steps}, log_every={log_every} (est ~{(steps / probe_sps) / 60.0:.1f} min)")

    model_out = os.path.join(OUT_DIR, f"scar_lean_d{D_MODEL}_tinystories.sfield.scar")
    uscar_out = os.path.join(OUT_DIR, f"scar_lean_d{D_MODEL}_tinystories.uscar")
    stel_out = os.path.join(OUT_DIR, f"scar_lean_d{D_MODEL}_tinystories.stel")
    best_model_out = model_out[:-len(".sfield.scar")] + ".best.sfield.scar"
    best_uscar_out = uscar_out[:-len(".uscar")] + ".best.uscar"
    for stale_p in (uscar_out, best_uscar_out):
        if os.path.exists(stale_p):
            os.remove(stale_p)
    t_tr0 = time.time()
    sh(
        [
            "stdbuf", "-oL", "-eL", os.path.join(build_dir, "scar_train"),
            "--lean", "--vernier-bits", "0", "--d-model", str(D_MODEL), "--cycles", str(NUM_CYCLES),
            "--base-rank", "8", "--scar-rank", "8", "--mos-rank", "4", "--mos-experts", "8", "--mos-topk", "1",
            "--batch-size", str(batch), "--seq-len", "2048", "--steps", str(steps), "--log-every", str(log_every),
            "--lr-e8", "0.020", "--lr-pole", "0.015", "--shard", shard_out,
            "--uscar", uscar_out, "--stel", stel_out, "--out", model_out,
        ],
        env=test_env,
    )
    train_sec = time.time() - t_tr0
    log(f"Training completed in {train_sec:.2f}s ({steps / max(train_sec, 1e-6):.2f} steps/s)")

    for p in (model_out, uscar_out, stel_out, best_model_out, best_uscar_out):
        if os.path.exists(p):
            sh([os.path.join(build_dir, "scar-cli"), "info", p])
    for prompt in ("Once upon a time, there was a little ", "One sunny morning, Lily found a "):
        sh([os.path.join(build_dir, "scar_lean_cuda"), "infer", "--model", model_out, "--uscar", uscar_out, "--backend", "cuda", "--prompt", prompt, "--gen-bytes", "160"])
    sh([os.path.join(build_dir, "scar_lean_cuda"), "bench", "--d-model", "128", "--batch", "2", "--seq-len", "128", "--steps", "4"])

    total_sec = time.time() - t0_all
    status_payload = {
        "status": "SUCCESS", "gpu_name": gpu_name, "vram_gib": round(vram_gib, 2), "sm_arch": target_sm,
        "arch_flags": arch_flags, "head_sha": head_sha, "corpus": corpus_used, "batch": batch, "steps": steps,
        "probe_sps": round(probe_sps, 3), "train_sec": round(train_sec, 2), "total_sec": round(total_sec, 2),
        "model_bytes": os.path.getsize(model_out), "uscar_bytes": os.path.getsize(uscar_out), "stel_bytes": os.path.getsize(stel_out),
    }
    if os.path.exists(best_model_out):
        status_payload["best_model_bytes"] = os.path.getsize(best_model_out)
    if os.path.exists(best_uscar_out):
        status_payload["best_uscar_bytes"] = os.path.getsize(best_uscar_out)
    write_status(status_payload)
    log(f"ALL DONE in {total_sec:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FATAL ERROR: {exc}\n{traceback.format_exc()}")
        write_status({"status": "ERROR", "error": str(exc)})
        sys.exit(1)
