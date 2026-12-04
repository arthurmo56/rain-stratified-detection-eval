"""Confere o porte do DeRaindrop contra a saida de exemplo do repositorio dos autores.

O repositorio traz 5 imagens em demo/input e a saida delas em demo/output, gerada em 2018 com PyTorch 0.3.1 e
CUDA. Aqui as 5 entradas passam pelo porte (torch moderno, CPU) e o resultado e' comparado com o demo/output.

Duas comparacoes, porque o demo/output e' JPEG (qualidade padrao 95 do cv2.imwrite):

1. so o porte: a saida do porte, gravada em JPEG do mesmo jeito que o predict.py dos autores faz, contra o
   demo/output. A diferenca que sobra e' do porte mais a da GPU de 2018 contra a CPU de hoje;
2. o porte em PNG (o que as runs usam) contra o demo/output, so para dar a escala.

O porte corta ate o multiplo de 4 (cortar_como_original=True) so nesta conferencia, como o predict.py dos
autores. As 5 imagens do demo tem 480x720, ja multiplos de 4: nada e' cortado.

    python experimentos/deraining/conferir_deraindrop.py [--saida <pasta>]
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import SMOKE, VENDOR  # noqa: E402
from deraining.deraindrop_nucleo import COMMIT_VENDOR, PESO_SHA256, carregar_gerador, derain  # noqa: E402


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--saida", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    vendor = VENDOR / "deraindrop"
    modelo = carregar_gerador(vendor, "cpu")
    run_id = f"{datetime.now():%Y%m%d-%H%M}-deraindrop-conferencia_demo"
    pasta = args.saida or SMOKE / run_id
    pasta.mkdir(parents=True, exist_ok=False)

    linhas = []
    for entrada in sorted((vendor / "demo" / "input").glob("*.jpg")):
        original = cv2.imread(str(vendor / "demo" / "output" / entrada.name))
        bgr = cv2.imread(str(entrada))
        t = time.perf_counter()
        meu = derain(modelo, bgr, "cpu", cortar_como_original=True)
        seg = time.perf_counter() - t
        assert meu.shape == original.shape, (meu.shape, original.shape)
        # o predict.py grava com cv2.imwrite(.jpg), qualidade padrao: faz o mesmo
        jpg = pasta / f"{entrada.stem}_porte.jpg"
        cv2.imwrite(str(jpg), meu)
        meu_jpg = cv2.imread(str(jpg))
        cv2.imwrite(str(pasta / f"{entrada.stem}_porte.png"), meu)
        d_jpg = np.abs(meu_jpg.astype(int) - original.astype(int))
        d_png = np.abs(meu.astype(int) - original.astype(int))
        d_entrada = np.abs(bgr.astype(int) - original.astype(int))
        linhas.append({
            "imagem": entrada.name, "tamanho": list(meu.shape[:2]), "segundos_cpu": round(seg, 2),
            "porte_jpg_vs_original": {"psnr_db": round(psnr(meu_jpg, original), 2), "dif_media": round(float(d_jpg.mean()), 3),
                                      "dif_max": int(d_jpg.max()), "pixels_dif_maior_que_4_pct": round(float((d_jpg > 4).mean() * 100), 3)},
            "porte_png_vs_original": {"psnr_db": round(psnr(meu, original), 2), "dif_media": round(float(d_png.mean()), 3),
                                      "dif_max": int(d_png.max())},
            "referencia_entrada_vs_original": {"psnr_db": round(psnr(bgr, original), 2), "dif_media": round(float(d_entrada.mean()), 3)},
        })
        # painel: entrada | saida dos autores | porte
        cv2.imwrite(str(pasta / f"{entrada.stem}_painel.jpg"), np.hstack([bgr, original, meu]))
        print(entrada.name, linhas[-1]["porte_jpg_vs_original"], f"{seg:.1f} s", flush=True)

    resumo = {
        "run_id": run_id, "data": datetime.now().isoformat(timespec="seconds"),
        "o_que_e": "conferencia do porte do DeRaindrop contra demo/output do repositorio dos autores",
        "commit_vendor": {"deraindrop": COMMIT_VENDOR}, "peso_sha256": PESO_SHA256,
        "saida_dos_autores": "demo/output/*.jpg, gerada em 2018 (PyTorch 0.3.1, CUDA 8); commit 1f5c9a2 e seguintes",
        "bibliotecas": {"python": platform.python_version(), "torch": torch.__version__, "opencv-python": cv2.__version__},
        "imagens": linhas,
        "media_psnr_porte_jpg_vs_original": round(float(np.mean([l["porte_jpg_vs_original"]["psnr_db"] for l in linhas])), 2),
    }
    (pasta / "conferencia.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPSNR medio do porte (em JPEG) contra a saida dos autores: {resumo['media_psnr_porte_jpg_vs_original']} dB")
    print(f"pasta: {pasta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
