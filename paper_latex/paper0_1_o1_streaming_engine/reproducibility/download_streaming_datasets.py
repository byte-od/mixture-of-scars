#!/usr/bin/env python3
"""Download and SHA-256 verify public continuous streaming datasets for Paper 0.1.

Datasets:
  1. SMD (Server Machine Dataset, Su et al., KDD 2019, NetManAIOps/OmniAnomaly)
     - machine-1-1, machine-2-1, machine-3-2 (38 channels, train + test + test_label)
  2. SKAB (Skoltech Anomaly Benchmark, Katser & Kozitsin, 2020, waico/SKAB)
     - valve1/0.csv, valve2/0.csv, other/1.csv (8 industrial sensors + anomaly/changepoint)
  3. NAB (Numenta Anomaly Benchmark, Lavin & Ahmad, 2015, numenta/NAB)
     - realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv
     - realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv
     - realKnownCause/machine_temperature_system_failure.csv
     - labels/combined_windows.json
  4. Existing SHA-256-verified public physical streams in data/public_physical_benchmarks/:
     - PhysioNet EEGMMIDB (s001r04_motor_task.edf, 64 channels)
     - MIT-BIH Arrhythmia Record 119 (.dat, .hea, .atr, 1,987 annotated beats, 444 PVCs)
     - NASA Space Shuttle Telemetry (nasa_shuttle.zip, 8 sensors, 14,500 test frames)
     - EarthScope 2024 Mw 7.5 Noto Seismogram (earthscope_majo_noto_2024_bh3.geocsv, 40 Hz 3-ch)

Usage:
  python3 download_streaming_datasets.py [--verify-only]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
STREAM_DIR = REPO_ROOT / "data" / "public_streaming_benchmarks"
PHYS_DIR = REPO_ROOT / "data" / "public_physical_benchmarks"
OUT_DIR = Path(__file__).resolve().parent / "out"

# Remote public datasets (pinned SHA-256 filled after verified first fetch;
# empty string means record and report on bootstrap, non-empty enforces strict match).
REMOTE_FILES: list[dict[str, str]] = [
    # SMD (38-channel production server telemetry)
    {
        "id": "smd_m1_1_train",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-1-1_train.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/train/machine-1-1.txt",
        "sha256": "ecebd2933ccdc1126e2abbfb538762dbde16410cebc77257a7b96e1e1fbcf753",
    },
    {
        "id": "smd_m1_1_test",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-1-1_test.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-1-1.txt",
        "sha256": "bdb801d8d52ce6b0c4a20c310edf31b5cee9bc82eb84fb38e7d4a19309b16ddb",
    },
    {
        "id": "smd_m1_1_label",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-1-1_label.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-1-1.txt",
        "sha256": "cddf33441ae480c6074e173c897d4715eb893f24a7078d3d3e1b79b200c7cd19",
    },
    {
        "id": "smd_m2_1_train",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-2-1_train.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/train/machine-2-1.txt",
        "sha256": "d6eb13ff74a537cf33686319fffdd4cdcb394862570a3acd519b4c37af97cd2e",
    },
    {
        "id": "smd_m2_1_test",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-2-1_test.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-2-1.txt",
        "sha256": "2d103661799271be958227907950a1c76803356442d60a4070671cc0abbefb20",
    },
    {
        "id": "smd_m2_1_label",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-2-1_label.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-2-1.txt",
        "sha256": "416dd20a447f38b8d9394382293ed44f509c1c3f99c4aa2fbff179498626dbdc",
    },
    {
        "id": "smd_m3_2_train",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-3-2_train.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/train/machine-3-2.txt",
        "sha256": "7cabed178422f7772425c6cabc3c20a1f7dedc3ab2a950f90a9edfcef3b5b3e3",
    },
    {
        "id": "smd_m3_2_test",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-3-2_test.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-3-2.txt",
        "sha256": "5f83ded5fbfb9b682030bdd7dd82eb53a77f9caa3773ddcc7e38db73c25db46e",
    },
    {
        "id": "smd_m3_2_label",
        "domain": "Server Telemetry (SMD)",
        "relpath": "smd/machine-3-2_label.txt",
        "url": "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-3-2.txt",
        "sha256": "1bbf4223cc6083f718f1d6022e2a48d48af44b08cdfa80048aa51af34d5111c3",
    },
    # SKAB (8-channel industrial water-circulation testbed)
    {
        "id": "skab_valve1_0",
        "domain": "Industrial IoT (SKAB)",
        "relpath": "skab/valve1_0.csv",
        "url": "https://raw.githubusercontent.com/waico/SKAB/master/data/valve1/0.csv",
        "sha256": "16af3f71313a23dd33d9b7b8065d836d05c3f9257588881cc7fbe07c076d9dc8",
    },
    {
        "id": "skab_valve2_0",
        "domain": "Industrial IoT (SKAB)",
        "relpath": "skab/valve2_0.csv",
        "url": "https://raw.githubusercontent.com/waico/SKAB/master/data/valve2/0.csv",
        "sha256": "a6670e7a68c7c6ba62c649bd9d350633e80db624578e9529f2b736ced5e32bde",
    },
    {
        "id": "skab_other_1",
        "domain": "Industrial IoT (SKAB)",
        "relpath": "skab/other_1.csv",
        "url": "https://raw.githubusercontent.com/waico/SKAB/master/data/other/1.csv",
        "sha256": "3beaf861bdfe9b4f4eff8e7567c1dd3f506fbd0ce667fc9399d04bd2dc70623d",
    },
    # NAB (Numenta Anomaly Benchmark real streams + official windows)
    {
        "id": "nab_ec2_24ae8d",
        "domain": "Cloud Telemetry (NAB)",
        "relpath": "nab/ec2_cpu_utilization_24ae8d.csv",
        "url": "https://raw.githubusercontent.com/numenta/NAB/master/data/realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
        "sha256": "ab446fbd8b9f37507eb2fdb06315826d8daeef02e241133ce06e0ee571ba53d9",
    },
    {
        "id": "nab_ec2_825cc2",
        "domain": "Cloud Telemetry (NAB)",
        "relpath": "nab/ec2_cpu_utilization_825cc2.csv",
        "url": "https://raw.githubusercontent.com/numenta/NAB/master/data/realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv",
        "sha256": "d768419037c9db269343822957314f57ee21a7d9a4d41df2add0d1ba45ba84de",
    },
    {
        "id": "nab_machine_temp",
        "domain": "Industrial Sensor (NAB)",
        "relpath": "nab/machine_temperature_system_failure.csv",
        "url": "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/machine_temperature_system_failure.csv",
        "sha256": "92bf5b87fc7f9bba8ca0b7ec63ccaac8cb4a1371a258e8c29a10ae9c018d82a4",
    },
    {
        "id": "nab_combined_windows",
        "domain": "Cloud Telemetry (NAB Labels)",
        "relpath": "nab/combined_windows.json",
        "url": "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json",
        "sha256": "1e1fbc4601321aad8d0f8b3784c8134299379f68f6c1f7777565f8ffd57ab6b1",
    },
]

EXISTING_PHYS_FILES: list[dict[str, str]] = [
    {
        "id": "physionet_eeg_motor",
        "domain": "Cortical EEG (PhysioNet)",
        "relpath": "physionet_s001r04_motor_task.edf",
        "url": "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf",
        "sha256": "3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d",
    },
    {
        "id": "mitbih_119_dat",
        "domain": "Holter ECG (MIT-BIH)",
        "relpath": "mitbih_119.dat",
        "url": "https://physionet.org/files/mitdb/1.0.0/119.dat",
        "sha256": "02a286a28e69b441568add915f16a2856b22bab893bf8729ee9654411ed3a5aa",
    },
    {
        "id": "mitbih_119_hea",
        "domain": "Holter ECG (MIT-BIH)",
        "relpath": "mitbih_119.hea",
        "url": "https://physionet.org/files/mitdb/1.0.0/119.hea",
        "sha256": "658f01382d7280a06e2f4c06363569d477394a6898c69ee788bb383f6092df63",
    },
    {
        "id": "mitbih_119_atr",
        "domain": "Holter ECG (MIT-BIH)",
        "relpath": "mitbih_119.atr",
        "url": "https://physionet.org/files/mitdb/1.0.0/119.atr",
        "sha256": "fd919c8ea20eed4a22fb37984977f30ce48d382eefd2d90934bf947a88e0fd7b",
    },
    {
        "id": "nasa_shuttle_zip",
        "domain": "Spacecraft Bus (NASA)",
        "relpath": "nasa_shuttle.zip",
        "url": "https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip",
        "sha256": "a03e1f23755093eff5b8d9656f944ae3240a376065cf4360d090f5fe0aff9bef",
    },
    {
        "id": "earthscope_noto_2024",
        "domain": "Seismology (EarthScope 2024)",
        "relpath": "earthscope_majo_noto_2024_bh3.geocsv",
        "url": "https://service.earthscope.org/fdsnws/dataselect/1/query?net=IU&sta=MAJO&loc=00&cha=BHZ,BH1,BH2&start=2024-01-01T07:05:00&end=2024-01-01T07:38:00&format=geocsv",
        "sha256": "a2ac45ff74246bb9d5ba0bd26f8c2094cc05e424f037e86857598f6da53332bc",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "scar-paper01-repro/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out.write(buf)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="Read-only verification of local files; never downloads or overwrites manifest.")
    args = ap.parse_args()

    rows: list[tuple[str, str, str, int, str, str]] = []
    errors = 0

    for base_dir, prefix, items in (
        (STREAM_DIR, "data/public_streaming_benchmarks", REMOTE_FILES),
        (PHYS_DIR, "data/public_physical_benchmarks", EXISTING_PHYS_FILES),
    ):
        for item in items:
            dst = base_dir / item["relpath"]
            downloaded_now = False
            if not dst.exists():
                if args.verify_only:
                    print(f"[MISS] {item['id']}: {dst}", file=sys.stderr)
                    errors += 1
                    continue
                try:
                    print(f"[GET ] {item['id']} <- {item['url']}")
                    download_file(item["url"], dst)
                    downloaded_now = True
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    print(f"[FAIL] {item['id']}: {exc}", file=sys.stderr)
                    errors += 1
                    continue
            digest = sha256_file(dst)
            size = dst.stat().st_size
            expected = item.get("sha256", "")
            if expected and digest != expected:
                print(f"[BAD ] {item['id']}: expected {expected}, got {digest}", file=sys.stderr)
                if downloaded_now:
                    try:
                        dst.unlink()
                    except OSError:
                        pass
                errors += 1
                continue
            status = "VERIFIED" if expected else "RECORDED"
            print(f"[{status:8s}] {item['id']:22s} {size:10d} B  sha256={digest}")
            rows.append((item["id"], item["domain"], f"{prefix}/{item['relpath']}", size, digest, item["url"]))

    total_bytes = sum(r[3] for r in rows)
    if args.verify_only:
        print(f"\nRead-only verification complete ({len(rows)} files, {total_bytes / (1024*1024):.2f} MiB, errors={errors})")
        return 1 if errors else 0

    if errors == 0:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        manifest_path = OUT_DIR / "manifest_streaming.tsv"
        tmp_manifest = manifest_path.with_suffix(".tsv.part")
        with tmp_manifest.open("w", encoding="utf-8") as f:
            f.write("id\tdomain\trelpath\tbytes\tsha256\tsource\n")
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
        os.replace(tmp_manifest, manifest_path)
        print(f"\nManifest written atomically: {manifest_path} ({len(rows)} files, {total_bytes / (1024*1024):.2f} MiB, errors=0)")
    else:
        print(f"\nManifest NOT overwritten due to {errors} error(s).", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
