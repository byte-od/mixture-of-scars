#!/usr/bin/env python3
"""
paper_latex/paper1_scientific_scarcodec/reproducibility/bench_paper1_competitors.py

Path-independent external competitor harness (strictly outside native/) benchmarking:
  - ZFP 1.0.1 (fixed-rate for O(1) iso-ratio, fixed-accuracy for L_inf & RD disclosure, reversible for 0-ULP)
  - SZ3 3.4.0 (full-chunk abs-bounded + tiled sub-chunks)
  - SPERR 0.8.5 (full-chunk bpp/pwe + tiled sub-chunks + subprocess raw-NaN SIGABRT detection)
  - C-Blosc2 3.6.1 (Zstd-5 + Bitshuffle lossless + micro-tile seek)
on bit-identical binary tensors exported by bench_paper1_native.
"""
import csv
import math
import os
import statistics
import subprocess
import sys
import time
import numpy as np
import imagecodecs as ic

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SCRIPT_DIR, "out")
TDIR = os.path.join(OUT_DIR, "tensors")
FDIR = os.path.join(OUT_DIR, "fig_dumps")
NBIN = os.path.join(SCRIPT_DIR, "bench_paper1_native")

V3_DATASETS = [
    ("jwst_miri_2d",   "jwst_miri_2d",         (295, 294),     ("vq4", "e8"), None, None, "linf_5.0", 5.0),
    ("jwst_miri_3d",   "jwst_miri_3d",         (544, 35, 33),  ("vq4",),      None, "jwst_miri_3d_fov.u8", None, None),
    ("erosita_dr1_2d", "erosita_dr1_2d",       (2100, 2100),   ("vq4", "e8"), None, None, "linf_0.05", 0.05),
    ("noaa_v21_3d",    "noaa_v21_3d",          (12, 360, 720), ("vq4",),      "noaa_v21_lsmask.f32", None, "linf_0.50", 0.50),
    ("noto_2024_2d",   "noto_2024_2d",         (336, 640),     ("vq4", "e8"), None, None, "linf_100k", 100000.0),
    ("gw230529_l1",    "gw230529_l1_clean_2d", (256, 512),     ("vq4", "e8"), None, None, None, None),
    ("gw200129_h1",    "gw200129_h1_clean_2d", (256, 512),     ("vq4", "e8"), None, None, None, None),
    ("gw200129_l1",    "gw200129_l1_clean_2d", (256, 512),     ("vq4", "e8"), None, None, None, None),
]

V2_DATASETS = [
    ("spitzer_2d",  "spitzer_2d",          (513, 1025),    ("vq4", "e8"), None, None, "linf_12.0", 12.0),
    ("bolocam_2d",  "bolocam_2d",          (638, 640),     ("vq4", "e8"), None, None, "linf_0.05", 0.05),
    ("rosat_2d",    "rosat_2d",            (240, 480),     ("vq4", "e8"), None, None, "linf_25.0", 25.0),
    ("fcrao_3d",    "fcrao_3d",            (53, 105, 105), ("vq4", "e8"), None, None, "linf_0.50", 0.50),
    ("noaa_v2_3d",  "noaa_v2_3d",          (12, 180, 360), ("vq4", "e8"), "noaa_v2_lsmask.f32", None, "linf_0.50", 0.50),
    ("tohoku_2d",   "tohoku_2d",           (336, 640),     ("vq4", "e8"), None, None, "linf_5000", 5000.0),
    ("mitbih_2d",   "mitbih_2d",           (2030, 640),    ("vq4", "e8"), None, None, "linf_0.050", 0.050),
    ("gw150914_h1", "gw150914_h1_clean_2d",(256, 512),     ("vq4", "e8"), None, None, "linf_1e-20", 1e-20),
    ("gw150914_l1", "gw150914_l1_clean_2d",(256, 512),     ("vq4", "e8"), None, None, None, None),
]

LIGO_META = {
    "gw230529_l1": ("15.2", "16.2"),
    "gw200129_h1": ("14.9", "15.9"),
    "gw200129_l1": ("14.9", "15.9"),
    "gw150914_h1": ("15.25", "15.46"),
    "gw150914_l1": ("15.25", "15.46"),
}

RAW_NAN_ARCHIVES = [
    ("spitzer_raw_nan",        (513, 1025),   12.0),
    ("bolocam_raw_nan",        (638, 640),    0.05),
    ("jwst_miri_2d_raw_nan",   (295, 294),    0.5),
    ("jwst_miri_3d_raw_nan",   (544, 35, 33), 15.0),
    ("erosita_dr1_2d_raw_nan", (2100, 2100),  0.05),
]


def load_f32(stem, shape):
    return np.fromfile(os.path.join(TDIR, f"{stem}.f32"), dtype=np.float32).reshape(shape)


def time_fn(fn, n_warm=1, n_runs=5):
    res = None
    for _ in range(n_warm):
        res = fn()
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    med = statistics.median(ts)
    iqr = ts[(3 * len(ts)) // 4] - ts[len(ts) // 4]
    return res, med, iqr, ts[0], ts[-1]


def compute_metrics(gt, rec, spatial_mask=None, fov_mask=None):
    gt64 = gt.astype(np.float64)
    rec64 = rec.astype(np.float64)
    if not np.all(np.isfinite(rec64)):
        return (float("nan"),) * 5
    diff = np.abs(gt64 - rec64)
    linf = float(np.max(diff))
    rmse_all = float(np.sqrt(np.mean(diff ** 2)))
    if spatial_mask is not None:
        m_ocean = np.broadcast_to(spatial_mask > 0.5, gt.shape)
        m_land = ~m_ocean
        rmse_fin = float(np.sqrt(np.mean((gt64[m_ocean] - rec64[m_ocean]) ** 2)))
        z_bleed = float(np.max(np.abs(rec64[m_land]))) if np.any(m_land) else 0.0
    else:
        rmse_fin = float(np.sqrt(np.mean((gt64[fov_mask] - rec64[fov_mask]) ** 2))) if fov_mask is not None else rmse_all
        zmask = (gt == 0.0)
        z_bleed = float(np.max(np.abs(rec64[zmask]))) if np.any(zmask) else 0.0
    flat_gt = np.abs(gt64.ravel())
    flat_diff = diff.ravel()
    top32_idx = np.argpartition(flat_gt, -32)[-32:]
    top32 = float(np.max(flat_diff[top32_idx]))
    return (rmse_all, rmse_fin, linf, top32, z_bleed)


def sz3_bisect(arr, target_ratio):
    raw_bytes = arr.nbytes
    rng = float(np.max(arr.astype(np.float64)) - np.min(arr.astype(np.float64)))
    if rng <= 0.0:
        return None
    lo, hi = rng * 1e-9, rng * 0.5
    best, best_err = None, 1e9
    for _ in range(20):
        mid = math.sqrt(lo * hi)
        try:
            b = ic.sz3_encode(arr, mode="abs", abs=mid)
        except Exception:
            hi = mid
            continue
        r = raw_bytes / len(b)
        err = abs(r - target_ratio) / target_ratio
        if err < best_err:
            best_err = err
            best = (mid, b)
        if r < target_ratio:
            lo = mid
        else:
            hi = mid
    return best


def eval_ligo_cos(ds_name, rec2d):
    ws, we = LIGO_META[ds_name]
    tmp = os.path.join(OUT_DIR, f"tmp_ligo_{ds_name}.f32")
    rec2d.astype(np.float32).tofile(tmp)
    out = subprocess.check_output(
        [NBIN, "--ligo-cos",
         os.path.join(TDIR, f"{ds_name}_psd.f64"),
         os.path.join(TDIR, f"{ds_name}_wgt.f32"),
         ws, we, tmp],
        text=True,
    ).strip()
    os.unlink(tmp)
    return float(out)


def whiten_ligo(ds_name, rec2d, out_path):
    tmp = os.path.join(OUT_DIR, f"tmp_wh_{ds_name}.f32")
    rec2d.astype(np.float32).tofile(tmp)
    subprocess.check_call([
        NBIN, "--whiten",
        os.path.join(TDIR, f"{ds_name}_psd.f64"), tmp, out_path
    ])
    os.unlink(tmp)


def eval_stalta_noto(rec_bhz, dump_out=None):
    tmp = os.path.join(OUT_DIR, "tmp_noto_bhz.f32")
    rec_bhz.astype(np.float32).tofile(tmp)
    out = subprocess.check_output(
        [NBIN, "--stalta-noto", os.path.join(TDIR, "noto_2024_bhz.f32"), tmp],
        text=True,
    ).strip()
    if dump_out is not None:
        subprocess.check_call([NBIN, "--stalta", tmp, dump_out])
    os.unlink(tmp)
    parts = out.split("\t")
    return int(parts[0]), float(parts[1])


def sperr_subprocess_nan_test(raw_path, shape):
    code = (
        f"import numpy as np, imagecodecs as ic\n"
        f"a = np.fromfile({raw_path!r}, dtype=np.float32).reshape({shape!r})\n"
        f"b = ic.sperr_encode(a, level=3.0, mode='bpp', numthreads=1)\n"
        f"r = ic.sperr_decode(b, numthreads=1)\n"
        f"print(len(b), int(np.sum(np.isnan(r))))\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        return f"SIGABRT(rc={p.returncode})"
    return f"OK({p.stdout.strip()})"


def load_tsv_map(path):
    d = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[(r["dataset"], r["tier"])] = r
    return d


def write_tsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def main():
    print(f"=== Competitor Libraries: ZFP={ic.zfp_version()} | SZ3={ic.sz3_version()} | SPERR={ic.sperr_version()} | BLOSC2={ic.blosc2_version()} ===")
    os.makedirs(FDIR, exist_ok=True)
    nat_v3 = load_tsv_map(os.path.join(OUT_DIR, "native_v3_results.tsv"))
    nat_v2 = load_tsv_map(os.path.join(OUT_DIR, "native_v2_results.tsv"))

    hdr = ["regime", "dataset", "tier", "codec", "param", "raw_bytes", "comp_bytes",
           "ratio_x", "rmse", "fin_rmse", "linf", "top32_peak", "zero_bleed",
           "enc_mbs", "dec_mbs", "extra"]

    # ==================== [1] MODERN ERA v3 ====================
    rows_v3 = []
    def add_v3(regime, ds, tier, codec, param, raw_b, comp_b, rx, rm, rf, li, t32, zb, em, dm, extra):
        rows_v3.append([regime, ds, tier, codec, param, raw_b, comp_b, f"{rx:.4f}",
                        f"{rm:.6g}", f"{rf:.6g}", f"{li:.6g}", f"{t32:.6g}", f"{zb:.6g}",
                        f"{em:.2f}", f"{dm:.2f}", extra])

    print("[1/4] Modern Era v3 iso-ratio + L_inf + Noto STA/LTA + LIGO F64...")
    for ds, fstem, shape, tiers, mask_f, fov_f, linf_tier, linf_tol in V3_DATASETS:
        arr = load_f32(fstem, shape)
        smask = np.fromfile(os.path.join(TDIR, mask_f), dtype=np.float32).reshape(shape[1], shape[2]) if mask_f else None
        fmask = (np.fromfile(os.path.join(TDIR, fov_f), dtype=np.uint8).reshape(shape) != 0) if fov_f else None
        raw_mb = arr.nbytes / 1e6
        n_runs = 3 if arr.nbytes > 10_000_000 else 5

        for tier in tiers:
            nr = nat_v3[(ds, tier)]
            tgt_r, tgt_bpp = float(nr["ratio_x"]), float(nr["bpp"])

            # ZFP 1.0.1 (fixed-rate, O(1))
            b, te, *_ = time_fn(lambda: ic.zfp_encode(arr, level=tgt_bpp, mode="rate", numthreads=1), 1, n_runs)
            rec, td, *_ = time_fn(lambda: ic.zfp_decode(b, numthreads=1), 1, n_runs)
            rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, fmask)
            extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
            add_v3("iso_ratio", ds, tier, "ZFP-1.0.1-rate", f"rate={tgt_bpp:.3f}", arr.nbytes, len(b),
                   arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)

            # Dump Fig 2 & Fig 3c genuine ZFP fixed-rate reconstructions
            if tier == "vq4":
                if ds == "jwst_miri_2d":
                    rec.astype(np.float32).tofile(os.path.join(FDIR, "jwst_2d_zfp_vq4.f32"))
                elif ds == "erosita_dr1_2d":
                    rec.astype(np.float32).tofile(os.path.join(FDIR, "erosita_2d_zfp_vq4.f32"))
                elif ds == "noaa_v21_3d":
                    rec.astype(np.float32).tofile(os.path.join(FDIR, "noaa_v21_3d_zfp.f32"))
                elif ds == "gw200129_l1":
                    whiten_ligo(ds, rec, os.path.join(FDIR, "gw200129_l1_wrec_zfp.f32"))

            # SZ3 3.4.0 (full-chunk)
            best = sz3_bisect(arr, tgt_r)
            if best:
                ap, _ = best
                b, te, *_ = time_fn(lambda: ic.sz3_encode(arr, mode="abs", abs=ap), 1, n_runs)
                rec, td, *_ = time_fn(lambda: ic.sz3_decode(b, shape=arr.shape, dtype=arr.dtype), 1, n_runs)
                rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, fmask)
                extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
                add_v3("iso_ratio", ds, tier, "SZ3-3.4.0", f"abs={ap:.4g}", arr.nbytes, len(b),
                       arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)

            # SPERR 0.8.5 (full-chunk)
            b, te, *_ = time_fn(lambda: ic.sperr_encode(arr, level=tgt_bpp, mode="bpp", numthreads=1), 1, n_runs)
            rec, td, *_ = time_fn(lambda: ic.sperr_decode(b, numthreads=1), 1, n_runs)
            rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, fmask)
            extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
            add_v3("iso_ratio", ds, tier, "SPERR-0.8.5", f"bpp={tgt_bpp:.3f}", arr.nbytes, len(b),
                   arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)

        # Strict L_inf regime (ZFP uses fixed-accuracy mode here — explicitly labeled!)
        if linf_tier and (ds, linf_tier) in nat_v3:
            for cname, fn_enc, fn_dec in [
                ("ZFP-1.0.1-acc", lambda: ic.zfp_encode(arr, level=linf_tol, mode="accuracy", numthreads=1), lambda b: ic.zfp_decode(b, numthreads=1)),
                ("SZ3-3.4.0", lambda: ic.sz3_encode(arr, mode="abs", abs=linf_tol), lambda b: ic.sz3_decode(b, shape=arr.shape, dtype=arr.dtype)),
                ("SPERR-0.8.5", lambda: ic.sperr_encode(arr, level=linf_tol, mode="pwe", numthreads=1), lambda b: ic.sperr_decode(b, numthreads=1)),
            ]:
                b, te, *_ = time_fn(fn_enc, 1, n_runs)
                rec, td, *_ = time_fn(lambda: fn_dec(b), 1, n_runs)
                rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, fmask)
                add_v3("linf", ds, linf_tier, cname, f"tol={linf_tol}", arr.nbytes, len(b),
                       arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, "")

    # Noto 2024 40Hz BHZ STA/LTA (matched VQ4 ratio)
    bhz = load_f32("noto_2024_bhz", (112, 640))
    nr_bhz = nat_v3[("noto_2024_bhz", "vq4")]
    tgt_r, tgt_bpp = float(nr_bhz["ratio_x"]), float(nr_bhz["bpp"])
    bz = ic.zfp_encode(bhz, level=tgt_bpp, mode="rate", numthreads=1)
    rz = ic.zfp_decode(bz, numthreads=1)
    dz, cz = eval_stalta_noto(rz, os.path.join(FDIR, "noto_stalta_zfp.f32"))
    add_v3("stalta_40hz", "noto_2024_bhz", "vq4", "ZFP-1.0.1-rate", f"rate={tgt_bpp:.3f}",
           bhz.nbytes, len(bz), bhz.nbytes / len(bz), 0, 0, 0, 0, 0, 0, 0, f"delta={dz};cos={cz:.5f}")
    best_s = sz3_bisect(bhz, tgt_r)
    if best_s:
        ap, bs = best_s
        rs = ic.sz3_decode(bs, shape=bhz.shape, dtype=bhz.dtype)
        dsz, csz = eval_stalta_noto(rs, os.path.join(FDIR, "noto_stalta_sz3.f32"))
        add_v3("stalta_40hz", "noto_2024_bhz", "vq4", "SZ3-3.4.0", f"abs={ap:.4g}",
               bhz.nbytes, len(bs), bhz.nbytes / len(bs), 0, 0, 0, 0, 0, 0, 0, f"delta={dsz};cos={csz:.5f}")
    bsp = ic.sperr_encode(bhz, level=tgt_bpp, mode="bpp", numthreads=1)
    rsp = ic.sperr_decode(bsp, numthreads=1)
    dsp, csp = eval_stalta_noto(rsp, os.path.join(FDIR, "noto_stalta_sperr.f32"))
    add_v3("stalta_40hz", "noto_2024_bhz", "vq4", "SPERR-0.8.5", f"bpp={tgt_bpp:.3f}",
           bhz.nbytes, len(bsp), bhz.nbytes / len(bsp), 0, 0, 0, 0, 0, 0, 0, f"delta={dsp};cos={csp:.5f}")

    # LIGO O4a GW230529 L1 float64 (matched to live SZR6 v2 ratio)
    f64 = np.fromfile(os.path.join(TDIR, "gw230529_l1_raw.f64"), dtype=np.float64).reshape((256, 512))
    l2_gt = float(np.sqrt(np.mean(f64 ** 2)))
    nr_f64 = nat_v3[("gw230529_l1_f64", "szr6_vq4")]
    f64_r = float(nr_f64["ratio_x"])
    f64_bpp = 64.0 / f64_r
    bz = ic.zfp_encode(f64, level=f64_bpp, mode="rate", numthreads=1)
    rz = ic.zfp_decode(bz, numthreads=1)
    add_v3("f64_ligo", "gw230529_l1_f64", f"{f64_r:.2f}x", "ZFP-1.0.1-rate", f"rate={f64_bpp:.3f}",
           f64.nbytes, len(bz), f64.nbytes / len(bz), 0, float(np.sqrt(np.mean((f64 - rz) ** 2)) / l2_gt),
           0, 0, 0, 0, 0, "")
    best_f64 = sz3_bisect(f64, f64_r)
    if best_f64:
        ap, bs = best_f64
        rs = ic.sz3_decode(bs, shape=f64.shape, dtype=np.float64)
        add_v3("f64_ligo", "gw230529_l1_f64", f"{f64_r:.2f}x", "SZ3-3.4.0", f"abs={ap:.4g}",
               f64.nbytes, len(bs), f64.nbytes / len(bs), 0, float(np.sqrt(np.mean((f64 - rs) ** 2)) / l2_gt),
               0, 0, 0, 0, 0, "")
    bsp = ic.sperr_encode(f64, level=f64_bpp, mode="bpp", numthreads=1)
    rsp = ic.sperr_decode(bsp, numthreads=1)
    add_v3("f64_ligo", "gw230529_l1_f64", f"{f64_r:.2f}x", "SPERR-0.8.5", f"bpp={f64_bpp:.3f}",
           f64.nbytes, len(bsp), f64.nbytes / len(bsp), 0, float(np.sqrt(np.mean((f64 - rsp) ** 2)) / l2_gt),
           0, 0, 0, 0, 0, "")
    bb = ic.blosc2_encode(f64, level=5, codec="zstd", filters=["bitshuffle"], numthreads=1)
    add_v3("f64_ligo", "gw230529_l1_f64", "lossless", "Blosc2-3.6.1", "zstd5+bs",
           f64.nbytes, len(bb), f64.nbytes / len(bb), 0, 0.0, 0, 0, 0, 0, 0, "")

    write_tsv(os.path.join(OUT_DIR, "competitors_v3.tsv"), hdr, rows_v3)

    # ==================== [2] LEGACY v2 ====================
    rows_v2 = []
    def add_v2(regime, ds, tier, codec, param, raw_b, comp_b, rx, rm, rf, li, t32, zb, em, dm, extra):
        rows_v2.append([regime, ds, tier, codec, param, raw_b, comp_b, f"{rx:.4f}",
                        f"{rm:.6g}", f"{rf:.6g}", f"{li:.6g}", f"{t32:.6g}", f"{zb:.6g}",
                        f"{em:.2f}", f"{dm:.2f}", extra])

    print("[2/4] Legacy v2 iso-ratio + strict L_inf + 18-decade matrix (post-db50019 single-commit sync)...")
    for ds, fstem, shape, tiers, mask_f, fov_f, linf_tier, linf_tol in V2_DATASETS:
        arr = load_f32(fstem, shape)
        smask = np.fromfile(os.path.join(TDIR, mask_f), dtype=np.float32).reshape(shape[1], shape[2]) if mask_f else None
        raw_mb = arr.nbytes / 1e6
        n_runs = 3
        for tier in tiers:
            nr = nat_v2[(ds, tier)]
            tgt_r, tgt_bpp = float(nr["ratio_x"]), float(nr["bpp"])
            # ZFP fixed-rate
            b, te, *_ = time_fn(lambda: ic.zfp_encode(arr, level=tgt_bpp, mode="rate", numthreads=1), 1, n_runs)
            rec, td, *_ = time_fn(lambda: ic.zfp_decode(b, numthreads=1), 1, n_runs)
            rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, None)
            extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
            add_v2("iso_ratio", ds, tier, "ZFP-1.0.1-rate", f"rate={tgt_bpp:.3f}", arr.nbytes, len(b),
                   arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)
            # SZ3
            best = sz3_bisect(arr, tgt_r)
            if best:
                ap, _ = best
                b, te, *_ = time_fn(lambda: ic.sz3_encode(arr, mode="abs", abs=ap), 1, n_runs)
                rec, td, *_ = time_fn(lambda: ic.sz3_decode(b, shape=arr.shape, dtype=arr.dtype), 1, n_runs)
                rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, None)
                extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
                add_v2("iso_ratio", ds, tier, "SZ3-3.4.0", f"abs={ap:.4g}", arr.nbytes, len(b),
                       arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)
            # SPERR
            b, te, *_ = time_fn(lambda: ic.sperr_encode(arr, level=tgt_bpp, mode="bpp", numthreads=1), 1, n_runs)
            rec, td, *_ = time_fn(lambda: ic.sperr_decode(b, numthreads=1), 1, n_runs)
            rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, None)
            extra = f"ligo_cos={eval_ligo_cos(ds, rec):.5f}" if ds in LIGO_META else ""
            add_v2("iso_ratio", ds, tier, "SPERR-0.8.5", f"bpp={tgt_bpp:.3f}", arr.nbytes, len(b),
                   arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, extra)

        if linf_tier and (ds, linf_tier) in nat_v2:
            for cname, fn_enc, fn_dec in [
                ("ZFP-1.0.1-acc", lambda: ic.zfp_encode(arr, level=linf_tol, mode="accuracy", numthreads=1), lambda b: ic.zfp_decode(b, numthreads=1)),
                ("SZ3-3.4.0", lambda: ic.sz3_encode(arr, mode="abs", abs=linf_tol), lambda b: ic.sz3_decode(b, shape=arr.shape, dtype=arr.dtype)),
                ("SPERR-0.8.5", lambda: ic.sperr_encode(arr, level=linf_tol, mode="pwe", numthreads=1), lambda b: ic.sperr_decode(b, numthreads=1)),
            ]:
                b, te, *_ = time_fn(fn_enc, 1, n_runs)
                rec, td, *_ = time_fn(lambda: fn_dec(b), 1, n_runs)
                rm, rf, li, t32, zb = compute_metrics(arr, rec, smask, None)
                add_v2("linf", ds, linf_tier, cname, f"tol={linf_tol}", arr.nbytes, len(b),
                       arr.nbytes / len(b), rm, rf, li, t32, zb, raw_mb / te, raw_mb / td, "")

    # Controlled 18-decade heterogeneous matrix [32x77] matched to SC2DSCAR v3 (3.67x)
    het_p = os.path.join(TDIR, "hetero_18dec_32x77.f32")
    if os.path.exists(het_p):
        het = np.fromfile(het_p, dtype=np.float32).reshape((32, 77))
        gt0 = het[0].astype(np.float64)
        gt0_n = float(np.sqrt(np.mean(gt0 ** 2)))
        het_bpp = 32.0 / 3.6667
        bz = ic.zfp_encode(het, level=het_bpp, mode="rate", numthreads=1)
        rz = ic.zfp_decode(bz, numthreads=1)
        rel_z = float(np.sqrt(np.mean((gt0 - rz[0].astype(np.float64)) ** 2)) / gt0_n)
        add_v2("hetero_18dec", "hetero_18dec_32x77", "3.67x", "ZFP-1.0.1-rate", f"rate={het_bpp:.3f}",
               het.nbytes, len(bz), het.nbytes / len(bz), 0, rel_z, 0, 0, 0, 0, 0, f"row0_zero_pct={100.0*np.mean(rz[0]==0):.1f}")
        best_h = sz3_bisect(het, 3.6667)
        if best_h:
            ap, bs = best_h
            rs = ic.sz3_decode(bs, shape=het.shape, dtype=het.dtype)
            rel_s = float(np.sqrt(np.mean((gt0 - rs[0].astype(np.float64)) ** 2)) / gt0_n)
            add_v2("hetero_18dec", "hetero_18dec_32x77", "3.67x", "SZ3-3.4.0", f"abs={ap:.4g}",
                   het.nbytes, len(bs), het.nbytes / len(bs), 0, rel_s, 0, 0, 0, 0, 0, f"row0_zero_pct={100.0*np.mean(rs[0]==0):.1f}")
        bsp = ic.sperr_encode(het, level=het_bpp, mode="bpp", numthreads=1)
        rsp = ic.sperr_decode(bsp, numthreads=1)
        rel_sp = float(np.sqrt(np.mean((gt0 - rsp[0].astype(np.float64)) ** 2)) / gt0_n)
        add_v2("hetero_18dec", "hetero_18dec_32x77", "3.67x", "SPERR-0.8.5", f"bpp={het_bpp:.3f}",
               het.nbytes, len(bsp), het.nbytes / len(bsp), 0, rel_sp, 0, 0, 0, 0, 0, f"row0_zero_pct={100.0*np.mean(rsp[0]==0):.1f}")

    # Also test Legacy LIGO GW150914 H1 raw-strain failure for all 3 external codecs
    raw_h1 = load_f32("gw150914_h1_raw_2d", (256, 512))
    nr_h1 = nat_v2[("gw150914_h1", "vq4")]
    tgt_r, tgt_bpp = float(nr_h1["ratio_x"]), float(nr_h1["bpp"])
    bz = ic.zfp_encode(raw_h1, level=tgt_bpp, mode="rate", numthreads=1)
    cz = eval_ligo_cos("gw150914_h1", ic.zfp_decode(bz, numthreads=1))
    add_v2("ligo_raw", "gw150914_h1", "raw_vq4", "ZFP-1.0.1-rate", f"rate={tgt_bpp:.3f}", raw_h1.nbytes, len(bz),
           raw_h1.nbytes / len(bz), 0, 0, 0, 0, 0, 0, 0, f"ligo_cos={cz:.5f}")
    best_r = sz3_bisect(raw_h1, tgt_r)
    if best_r:
        ap, bs = best_r
        cs = eval_ligo_cos("gw150914_h1", ic.sz3_decode(bs, shape=raw_h1.shape, dtype=raw_h1.dtype))
        add_v2("ligo_raw", "gw150914_h1", "raw_vq4", "SZ3-3.4.0", f"abs={ap:.4g}", raw_h1.nbytes, len(bs),
               raw_h1.nbytes / len(bs), 0, 0, 0, 0, 0, 0, 0, f"ligo_cos={cs:.5f}")
    bsp = ic.sperr_encode(raw_h1, level=tgt_bpp, mode="bpp", numthreads=1)
    csp = eval_ligo_cos("gw150914_h1", ic.sperr_decode(bsp, numthreads=1))
    add_v2("ligo_raw", "gw150914_h1", "raw_vq4", "SPERR-0.8.5", f"bpp={tgt_bpp:.3f}", raw_h1.nbytes, len(bsp),
           raw_h1.nbytes / len(bsp), 0, 0, 0, 0, 0, 0, 0, f"ligo_cos={csp:.5f}")

    write_tsv(os.path.join(OUT_DIR, "competitors_v2.tsv"), hdr, rows_v2)

    # ==================== [3] ALL 5/5 RAW-NaN FITS (WITH fin_rmse!) ====================
    print("[3/4] All 5/5 Raw-NaN FITS archives (with finite-pixel RMSE)...")
    nan_rows = []
    for ds, shape, sz_tol in RAW_NAN_ARCHIVES:
        arr = load_f32(ds, shape)
        n_nans = int(np.sum(np.isnan(arr)))
        fin_mask = np.isfinite(arr)

        # ZFP lossy fixed-rate
        bz = ic.zfp_encode(arr, level=3.0, mode="rate", numthreads=1)
        rz = ic.zfp_decode(bz, numthreads=1)
        kz = int(np.sum(np.isnan(rz) & ~fin_mask))
        fin_ok_z = np.all(np.isfinite(rz[fin_mask]))
        fr_z = float(np.sqrt(np.mean((arr[fin_mask].astype(np.float64) - rz[fin_mask].astype(np.float64)) ** 2))) if fin_ok_z else float("nan")
        nan_rows.append([ds, "ZFP-1.0.1-rate3", f"{arr.nbytes / len(bz):.4f}", kz, n_nans, f"{fr_z:.6g}", "OK"])

        # ZFP reversible
        bzr = ic.zfp_encode(arr, mode="reversible", numthreads=1)
        rzr = ic.zfp_decode(bzr, numthreads=1)
        kzr = int(np.sum(np.isnan(rzr) & ~fin_mask))
        nan_rows.append([ds, "ZFP-1.0.1-rev", f"{arr.nbytes / len(bzr):.4f}", kzr, n_nans, "0", "OK"])

        # C-Blosc2 lossless
        bb = ic.blosc2_encode(arr, level=5, codec="zstd", filters=["bitshuffle"], numthreads=1)
        rb = np.frombuffer(ic.blosc2_decode(bb, numthreads=1), dtype=np.float32).reshape(shape)
        kb = int(np.sum(np.isnan(rb) & ~fin_mask))
        nan_rows.append([ds, "Blosc2-3.6.1", f"{arr.nbytes / len(bb):.4f}", kb, n_nans, "0", "OK"])

        # SZ3 full-chunk
        bs = ic.sz3_encode(arr, mode="abs", abs=sz_tol)
        rs = ic.sz3_decode(bs, shape=shape, dtype=np.float32)
        ks = int(np.sum(np.isnan(rs) & ~fin_mask))
        fin_ok_s = np.all(np.isfinite(rs[fin_mask]))
        fr_s = float(np.sqrt(np.mean((arr[fin_mask].astype(np.float64) - rs[fin_mask].astype(np.float64)) ** 2))) if fin_ok_s else float("nan")
        nan_rows.append([ds, f"SZ3-3.4.0(abs={sz_tol})", f"{arr.nbytes / len(bs):.4f}", ks, n_nans, f"{fr_s:.6g}", "OK"])

        # SPERR subprocess (catches SIGABRT)
        sp_st = sperr_subprocess_nan_test(os.path.join(TDIR, f"{ds}.f32"), shape)
        nan_rows.append([ds, "SPERR-0.8.5(bpp=3)", "0", 0, n_nans, "nan", sp_st])

    write_tsv(os.path.join(OUT_DIR, "raw_nan_competitors.tsv"),
              ["dataset", "codec", "ratio_x", "nan_kept", "nan_total", "fin_rmse", "status"], nan_rows)

    # ==================== [4] ISO-VQ4 SEEK LATENCY (FULL-CHUNK + TILED SUB-CHUNKS, WARMUP + MEDIAN/IQR) ====================
    print("[4/4] Spitzer iso-VQ4 full-chunk and Zarr-tiled sub-chunk seek timings (2 warmups + 9 repeats)...")
    sp = load_f32("spitzer_2d", (513, 1025))
    nr_sp = nat_v2[("spitzer_2d", "vq4")]
    sp_r, sp_bpp = float(nr_sp["ratio_x"]), float(nr_sp["bpp"])

    seek_rows = []
    # Full-chunk SZ3 (iso-VQ4)
    ap_sp, b_sz3 = sz3_bisect(sp, sp_r)
    _, med, iqr, vmin, vmax = time_fn(lambda: ic.sz3_decode(b_sz3, shape=sp.shape, dtype=sp.dtype)[256, 512:576], 2, 9)
    seek_rows.append(["sz3_full_513x1025_vq4", f"{sp.nbytes / len(b_sz3):.4f}", 2, 9,
                      f"{med * 1e6:.3f}", f"{iqr * 1e6:.3f}", f"{vmin * 1e6:.3f}", f"{vmax * 1e6:.3f}", "python_imagecodecs_1T"])

    # Full-chunk SPERR (iso-VQ4)
    b_sp = ic.sperr_encode(sp, level=sp_bpp, mode="bpp", numthreads=1)
    _, med, iqr, vmin, vmax = time_fn(lambda: ic.sperr_decode(b_sp, numthreads=1)[256, 512:576], 2, 9)
    seek_rows.append(["sperr_full_513x1025_vq4", f"{sp.nbytes / len(b_sp):.4f}", 2, 9,
                      f"{med * 1e6:.3f}", f"{iqr * 1e6:.3f}", f"{vmin * 1e6:.3f}", f"{vmax * 1e6:.3f}", "python_imagecodecs_1T"])

    # Tiled Zarr-style sub-chunks on [512x1024] crop
    sp_crop = np.ascontiguousarray(sp[:512, :1024])
    for name, th, tw, enc_fn, dec_fn in [
        ("sz3_tile_64x64_vq4", 64, 64,
         lambda x: ic.sz3_encode(x, mode="abs", abs=ap_sp),
         lambda b, x: ic.sz3_decode(b, shape=x.shape, dtype=x.dtype)),
        ("sperr_tile_64x64_vq4", 64, 64,
         lambda x: ic.sperr_encode(x, level=sp_bpp, mode="bpp", numthreads=1),
         lambda b, x: ic.sperr_decode(b, numthreads=1)),
        ("sz3_tile_4x64_vq4", 4, 64,
         lambda x: ic.sz3_encode(x, mode="abs", abs=ap_sp),
         lambda b, x: ic.sz3_decode(b, shape=x.shape, dtype=x.dtype)),
        ("blosc2_tile_1x64", 1, 64,
         lambda x: ic.blosc2_encode(x, level=5, codec="zstd", filters=["bitshuffle"], numthreads=1),
         lambda b, x: ic.blosc2_decode(b, numthreads=1)),
    ]:
        tiles = []
        tot_comp = 0
        for r0 in range(0, 512, th):
            for c0 in range(0, 1024, tw):
                sub = np.ascontiguousarray(sp_crop[r0:r0 + th, c0:c0 + tw])
                tb = enc_fn(sub)
                tot_comp += len(tb)
                tiles.append((tb, sub))
        # Time 200 random tile decodes per repeat (9 repeats after 2 warmups)
        rng = np.random.default_rng(42)
        idxs = rng.integers(0, len(tiles), size=200)
        def run_batch():
            for idx in idxs:
                tb, sub = tiles[idx]
                dec_fn(tb, sub)
        _, med, iqr, vmin, vmax = time_fn(run_batch, 2, 9)
        seek_rows.append([name, f"{sp_crop.nbytes / tot_comp:.4f}", 2, 9,
                          f"{(med / 200.0) * 1e6:.3f}", f"{(iqr / 200.0) * 1e6:.3f}",
                          f"{(vmin / 200.0) * 1e6:.3f}", f"{(vmax / 200.0) * 1e6:.3f}", "python_imagecodecs_1T_tiled"])

    write_tsv(os.path.join(OUT_DIR, "seek_competitors.tsv"),
              ["benchmark", "ratio_x", "warmups", "repeats", "median_us", "iqr_us", "min_us", "max_us", "note"], seek_rows)
    print(f"Complete! All competitor TSVs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
