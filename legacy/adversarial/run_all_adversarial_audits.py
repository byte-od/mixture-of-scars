#!/usr/bin/env python3
"""Master Runner for Latest Deterministic Adversarial Audits (`ScarCodec v6.5.0` + `ScarField v11.2.0`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial.audit_scar_codec_v6_5 import run_scar_codec_v6_5_adversarial_audit
from adversarial.audit_scar_field_v11_2 import run_scar_field_v11_2_adversarial_audit

SUMMARY_PATH = Path(__file__).resolve().parent / "results" / "master_adversarial_summary.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 92)
    print("ADVERSARIAL SCIENTIFIC VERIFICATION SUITE — SCARCODEC v6.5.0 & SCARFIELD v11.2.0")
    print("=" * 92)

    codec_rep = run_scar_codec_v6_5_adversarial_audit()
    print(
        f"[1/2] ScarCodec v6.5.0 audit completed in {codec_rep['elapsed_s']}s -> "
        f"results/scar_codec_v6_5_adversarial_telemetry.json"
    )

    field_rep = run_scar_field_v11_2_adversarial_audit()
    print(
        f"[2/2] ScarField v11.2.0 audit completed in {field_rep['elapsed_s']}s -> "
        f"results/scar_field_v11_2_adversarial_telemetry.json"
    )

    master = {
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "scar_codec_v6_5": codec_rep,
        "scar_field_v11_2": field_rep,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved master adversarial telemetry -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
