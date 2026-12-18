# Security Policy

## Supported Versions

Only the sovereign native stack in [`native/`](native/) (`v7.x`) is actively maintained and receives security fixes. Historical Python prototypes in [`legacy/`](legacy/) are frozen and unsupported.

| Version | Scope | Supported |
| :--- | :--- | :---: |
| **`v7.2.x`** (`native/`) | C11/SIMD, Apple Metal Zero-Copy, NVIDIA CUDA (`sm_75..sm_120`), containers & CLIs | ✅ Yes |
| **`v7.0.x` – `v7.1.x`** | Previous native releases | Upgrade to `v7.2.x` |
| **`<= v6.x` / `legacy/`** | Archived Python/PyTorch research prototypes | ❌ No |

---

## Security & Integrity Boundaries

1. **Zero Third-Party Runtime Dependencies:** Production libraries and CLIs in `native/` link strictly against standard OS/GPU system libraries (`libc`/`libm`/`libpthread`, Apple `Metal`/`Foundation`, NVIDIA CUDA runtime) — eliminating supply-chain attack surface from Python/PyTorch/NumPy/JSON/Pickle runtimes.
2. **Fail-Closed Container Verification (Law 1):** Untrusted binary containers (`.scar v6`, `SC2DSCAR v2/v3`, `SCARNDv1`, `SZR6 v1/v2`, `.sfield.scar v9`, `.uscar v2`, `.scarshard`, `.stel`) are validated in strict order before dereferencing payload offsets:
   `magic/version` → `hdr_crc32` → alignment & 64-bit overflow-checked bounds → global interval disjointness (`scar_spans64_verify_disjoint`) → `payload_crc32` → IEEE-754 finitude & canonical code checks.
3. **Filesystem & Concurrency Hardening:** `mmap` loaders reject symlinks, FIFOs, and non-regular files (`O_NOFOLLOW | O_NONBLOCK` + `S_ISREG`); output writers use atomic `O_CREAT | O_EXCL | O_NOFOLLOW` temp files + `fsync` + `rename`/`link` (zero `O_TRUNC` clobbering); path aliasing is checked prior to writes.
4. **Cryptographic Scope (CRC32 vs. AEAD):** IEEE 802.3 `CRC32` in the open-core containers protects against accidental bit-rot, truncation, and structural corruption; it is **not** a cryptographic MAC against an active adversary who can rewrite both payload and header CRC. Authenticated encryption (`ChaCha20-Poly1305` AEAD), off-FTL ratcheted KEKs, and multi-tenant verifiable crypto-shredding are scoped to the Paper 3 / Enterprise Security track.

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities via public GitHub Issues.**

Report suspected vulnerabilities privately using either:
1. **GitHub Private Vulnerability Reporting** (*Security → Advisories → Report a vulnerability* in this repository), or
2. **Email:** `reisfilho1116@gmail.com` with subject `[SECURITY] mixture-of-scars: <short summary>`.

Please include:
- Affected file(s), component, or container parser in `native/`
- OS, CPU/GPU architecture (`arm64`/`x86_64`, Metal/CUDA), compiler version, and build flags
- A minimal proof-of-concept input (e.g., forged container bytes or C11 reproducer) and observed failure (ASan/UBSan trace, crash, or logic bypass)

### Response Targets
- **Acknowledgment:** within **72 hours**
- **Triage & severity assessment:** within **7 days**
- **Coordinated disclosure:** **90 days** (or earlier once a verified patch and regression test are published in `native/tests/`).
