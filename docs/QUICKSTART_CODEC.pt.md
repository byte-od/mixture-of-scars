# Guia Rápido Científico do ScarCodec (60 Segundos)

> **Idioma / Language:** [English](./QUICKSTART_CODEC.md) · **Português (PT-BR)**

Faça benchmark ou comprima **seus próprios arquivos `.fits`, `.nc` (NetCDF-3 Classic), `.npy` (v1/v2/v3) ou binários crus `float32` `.bin`** em um único comando — **zero Python, zero bibliotecas externas, zero dependências de terceiros** (`Apache-2.0`).

> **Referências Publicadas e Reprodutibilidade:**
> - **Paper 1 (Codec Científico, 25 Arquivos Públicos 1992–2026):** DOI [`10.5281/zenodo.25297999`](https://doi.org/10.5281/zenodo.25297999)
> - **Paper 0.1 (`SCache` Streaming em RAM Constante $O(1)$):** DOI [`10.5281/zenodo.25308166`](https://doi.org/10.5281/zenodo.25308166)
> - **Arquivo de Software (`v7.2.0`):** DOI [`10.5281/zenodo.25393860`](https://doi.org/10.5281/zenodo.25393860)

---

## 1. Compilar em 10 Segundos (macOS ou Linux)

```bash
# Opção A: apenas clang/gcc + make (sem precisar de CMake)
make -C native c99          # Linux (x86_64 AVX2/FMA ou ARM64)
make -C native all          # macOS Apple Silicon (C11 SIMD + Apple Metal Zero-Copy)

# Opção B: CMake + instalação local/sistema + pkg-config
cmake -S native -B build_scar -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build_scar -j
cmake --install build_scar
```

---

## 2. Testar no Seu Próprio Arquivo Científico (`scar-cli bench-file`)

O `scar-cli` detecta automaticamente **FITS** (Primary HDU + MEF `IMAGE`/`SCI`, `BITPIX -32/-64/8/16/32`), **NetCDF-3 Classic** (`CDF\x01`/`CDF\x02`) e **`.npy`** (`v1.0/v2.0/v3.0`, `b1/i1/u1/i2/u2/i4/u4/i8/u8/f2/f4/f8`, LE/BE) pelos bytes mágicos, executa compressão completa + decodificação verificada por CRC32, reporta taxa de compressão, RMSE finito / Rel-RMSE / $L_\infty$ MaxAbs / SNR, preservação exata de `NaN` e isolamento `zero-bleed`, e mede a latência real de **leitura aleatória $O(1)$ por bloco** (`SC2DSCAR v2`) ou **fibra espectral de voxel** (`SCARNDv1`).

### Astronomia e Telescópios Espaciais (FITS 2D/3D — Seguro para `NaN` Bruto!)
```bash
# Imagem FITS 2D (ex.: JWST MIRI, eROSITA DR1, Spitzer, Bolocam) — padrão D4 VQ4:
./native/build/scar-cli bench-file sua_imagem.fits

# Preview visual PNG opcional sem dependências ([Original | Reconstruído | |Erro|], asinh, NaNs em ciano, origin=lower automático em FITS/CF; use --preview-flip-y para inverter):
./native/build/scar-cli bench-file sua_imagem.fits --preview-png preview.png

# Maior taxa de compressão com o reticulado Gosset E8 (1.000 bpw):
./native/build/scar-cli bench-file sua_imagem.fits --codec e8

# Limite estrito de erro absoluto L_inf (0 violações garantidas) + salvar container:
./native/build/scar-cli bench-file sua_imagem.fits --abs-tol 1e-3 --out sua_imagem.scar

# Lossless bit-a-bit estrito 0-ULP (float32 0-ULP; preserva -0.0, NaN, sNaN, +-Inf em .npy/.bin; pixels indefinidos FITS como NaN):
./native/build/scar-cli bench-file sua_imagem.fits --lossless

# Cubo espectral 3D (ex.: JWST MRS IFU, cubo espectral de rádio) — SCARNDv1 + strip O(k_spec):
./native/build/scar-cli bench-file seu_cubo_3d.fits --spectral-rank 16
```

### Oceano, Clima e Observação da Terra (NetCDF-3 Classic `.nc`)
```bash
# Seleciona automaticamente a maior variável numérica de dados (despriorizando eixos de coordenadas 1D):
./native/build/scar-cli bench-file noaa_oisst_v21_ltm_1991_2020.nc

# Ou especifique o nome exato da variável e o posto espectral:
./native/build/scar-cli bench-file oceano_sst.nc --var sst --spectral-rank 6 --codec d4
```

### Raio-X / TC / Ultrassom / Ensaios Não Destrutivos (`.npy` ou binário cru `float32` `.bin`)
```bash
# Array .npy direto (1D, 2D, 3D ou 4D; float16/32/64 ou int8..64 / uint8..64):
./native/build/scar-cli bench-file fatia_tomografia.npy --codec d4

# Binário cru float32 com forma 2D explícita:
./native/build/scar-cli bench-file quadro_detector.bin --rows 1024 --cols 2048 --codec e8
```

> **Nota sobre HDF5 / NetCDF-4 (`.h5`/`.nc4`), DICOM e TIFF:** plugins dinâmicos de filtro (`HDF5 H5Z`, `LibPressio`) estão planejados para uma onda posterior conforme a demanda da comunidade. O `scar-cli` detecta cabeçalhos mágicos HDF5/NetCDF-4 e CDF-5 e recusa de forma fail-closed (nunca interpreta como binário cru); para testar hoje um array vindo de `.h5`/`.nc4`/DICOM/TIFF, exporte-o para `.npy` ou binário cru `float32` `.bin` e passe diretamente ao `scar-cli bench-file`.

---

## 3. Comprimir, Inspecionar, Ler em $O(1)$ (`gather`) e Descomprimir

```bash
# Comprimir um arquivo FITS/NPY 2D diretamente para um container SC2DSCAR v2 com acesso O(1):
./native/build/scar-cli compress sua_imagem.fits saida.scar --codec d4 --max-spikes 0

# Inspecionar CRC32, dimensões, modo de codec e contagem de spikes:
./native/build/scar-cli info saida.scar

# Leitura aleatória O(1) de uma única faixa de 64 floats (sem descomprimir a matriz inteira!):
./native/build/scar-cli gather saida.scar faixa_64f.bin --row 128 --col-block 4

# Descomprimir de volta para binário cru float32:
./native/build/scar-cli decompress saida.scar reconstruido_f32.bin

# Container Zarr v3 (SZR6 v2) (também suporta arrays 3D/4D com shape[0] > 2048):
./native/build/scar-cli compress seu_volume.npy saida.szr6 --zarr --abs-tol 1e-4
```

---

## 4. Linkar em C / C++ via `pkg-config`

Após instalar com CMake (`cmake --install`), compile diretamente contra `libscar_codec`:

```c
// exemplo.c
#include "scar_scientific_codec.h"
#include "scar_physics_lab.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    ScarPhysicsTensorF32 t;
    if (scar_io_load_scientific_array_f32(argv[1], NULL, 0, &t, NULL, NULL, 0) != 0 || t.ndim != 2) {
        scar_physics_tensor_free(&t);
        fprintf(stderr, "Forneca um arquivo FITS, NetCDF-3 ou .npy 2D.\n");
        return 1;
    }
    ScarSci2DConfig cfg;
    scar_sci2d_default_config(&cfg, SCAR_SCI2D_CODEC_D4_VQ4);
    cfg.max_point_spikes = 0; // modo científico lossy (use cfg.exact_lossless = 1 para 0-ULP)

    size_t cap = scar_sci2d_max_encoded_bytes((uint32_t)t.shape[0], (uint32_t)t.shape[1], &cfg);
    uint8_t* blob = (uint8_t*)malloc(cap);
    size_t nbytes = scar_sci2d_encode_to_buf(t.data, (uint32_t)t.shape[0], (uint32_t)t.shape[1], &cfg, NULL, blob, cap);

    // Leitura aleatória zero-copy O(1) de um bloco (linha 0, bloco-coluna 0 -> 64 floats)
    ScarBlockViewV6 view;
    float blk64[64];
    if (nbytes > 0 && scar_block_view_v6_bind(blob, nbytes, 1, &view) == 0 &&
        scar_v6_read_2d_block_o1(&view, 0, 0, blk64) == 0) {
        printf("Comprimido %zu B -> %zu B (%.2fx) | blk64[0]=%g\n",
               t.numel * sizeof(float), nbytes, (double)(t.numel * sizeof(float)) / (double)nbytes, blk64[0]);
    }
    free(blob);
    scar_physics_tensor_free(&t);
    return 0;
}
```

```bash
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:$HOME/.local/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
cc -std=c11 -O3 exemplo.c $(pkg-config --cflags --libs scar_codec) -Wl,-rpath,"$(pkg-config --variable=libdir scar_codec)" -o exemplo
./exemplo sua_imagem.fits
```

---

## 5. Suíte Adversarial Offline, Streaming em RAM Constante $O(1)$ (`SCache`) e Benchmark Público

- **Executar a Suíte Adversarial Offline (Zero Downloads — `22` Gates, `48.127` Asserções Determinísticas):**
  ```bash
  (cd native && ./build/test_scar_scientific_adversarial)
  ```
- **Verificar a Suíte de 25 Arquivos Públicos do Paper 1:**
  ```bash
  python3 paper_latex/paper1_scientific_scarcodec/reproducibility/download_archives.py
  make -C native -f Makefile.physics clean gates
  ```
- **Telemetria Streaming em RAM Constante (`ScarPhysicalSCacheO1`, $\Delta\text{bytes} = 0$):** Veja [`native/include/codec/scar_scientific_codec.h`](../native/include/codec/scar_scientific_codec.h) e [`paper_latex/paper0_1_o1_streaming_engine/reproducibility/`](../paper_latex/paper0_1_o1_streaming_engine/reproducibility/).
- **Escopo Honesto e Limitações:** Para arrays suaves, finitos e sem máscaras onde acesso aleatório $O(1)$ por bloco e isolamento nativo por bitmask não são necessários, codecs de entropia por chunk inteiro (`SZ3`, `SPERR`) atingem taxa-distorção global mais alta; o `ScarCodec` foca em fluxos que exigem **acesso autocontido $O(1)$ por faixa de linha/voxel, isolamento nativo de `NaN`/zeros costeiros em um único arquivo `mmap`, zero dependências externas ou supressão oblíqua de interferência de banda estreita**.
