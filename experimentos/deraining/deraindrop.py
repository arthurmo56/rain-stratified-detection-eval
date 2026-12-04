"""Roda o DeRaindrop (Qian et al., CVPR 2018) nas imagens de chuva de um conjunto.

Segundo metodo de deraining, voltado para gota na lente. Igual ao PReNet (prenet.py): so o grupo chuva
passa pelo metodo, o controle segue com a imagem original, e a saida (PNG, mesmo tamanho da entrada, sem
nova compressao) vai para 100k_deraining/<run_id>/, fora do repositorio. O manifest vai para
resultados/deraining/<run_id>/ (ou resultados/smoke/ no smoke), com a mesma estrutura do PReNet, e o
`rodar.py --deraining <run_id>` le a saida do mesmo jeito.

O codigo dos autores fica em vendor/deraindrop no commit fixado e o porte esta em
deraindrop_nucleo.py (conferido contra o demo/output dos autores por conferir_deraindrop.py).

Tres usos:

    # smoke local, em CPU: as N primeiras imagens de chuva, ou as listadas
    python experimentos/deraining/deraindrop.py --conjunto pareado_completo_3para1 --limite 3
    python experimentos/deraining/deraindrop.py --conjunto pareado_completo_3para1 --imagens b1e1a7b8-0aec80e8.jpg

    # as 730 em CPU, sem o Colab
    python experimentos/deraining/deraindrop.py --conjunto pareado_completo_3para1

    # saida que veio do Colab (pasta baixada do Drive): confere e cria o manifest do repositorio
    python experimentos/deraining/deraindrop.py --conjunto pareado_completo_3para1 --importar <pasta>

Depois, os detectores na saida:

    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --deraining <run_id>
"""

import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import (CODIGO_RUN, CONJUNTOS, DERAINING, REPO, RESULTADOS_DERAINING,  # noqa: E402
                             SEED, SMOKE, SPLIT_AVALIACAO, VENDOR, imagens, verificar)
from config.setup_vendor import commits_atuais  # noqa: E402
from deraining.deraindrop_nucleo import (COMMIT_VENDOR, PESO_RELATIVO, PESO_SHA256,  # noqa: E402
                                         carregar_gerador, sha256)
from deraining.deraindrop_nucleo import derain  # noqa: E402
from deteccao.inferir import git, gravar_manifest  # noqa: E402
from deteccao.rodar import baixar_prioridade  # noqa: E402

DERAINDROP = VENDOR / "deraindrop"
GRUPO = "chuva"
PESO_TREINO = ("861 pares de treino do Raindrop de Qian et al. (2018): gota em vidro, fotografada de dia, com o "
               "par limpo. O README nao descreve como o gen.pkl foi gerado; a origem e' o commit f4abb1f do "
               "repositorio dos autores")


def manifest_base(run_id: str, smoke: bool, arquivo_conjunto: Path, n: int, alterado: bool, vendor_ok: bool) -> dict:
    return {
        "run_id": run_id,
        "data": datetime.now().isoformat(timespec="seconds"),
        "status": "em_execucao",
        "smoke_test": smoke,
        "metodo": "deraindrop",
        "peso": PESO_RELATIVO,
        "peso_sha256": PESO_SHA256,
        "peso_treino": PESO_TREINO,
        "aplicado_ao_grupo": GRUPO,
        "dataset": "BDD100K",
        "split": SPLIT_AVALIACAO,
        "subconjunto": arquivo_conjunto.name,
        "subconjunto_sha256": sha256(arquivo_conjunto),
        "n_imagens": n,
        "saida": f"{DERAINING.name}/{run_id}, PNG com o nome da imagem original, mesmo tamanho da entrada",
        "porte": "experimentos/deraining/deraindrop_nucleo.py: gerador dos autores com 3 remendos de texto "
                 "(.cuda() e F.tanh), entrada em BGR como no predict.py, preenchimento por reflexao ate o multiplo de 4 "
                 "e recorte (1280x720 ja e' multiplo de 4)",
        "seed": SEED,
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "commit_vendor": {"deraindrop": COMMIT_VENDOR},
        "vendor_no_commit_fixado": vendor_ok,
        "bibliotecas": {"python": platform.python_version(), "torch": torch.__version__,
                        "opencv-python": cv2.__version__, "numpy": np.__version__},
    }


def checar_vendor() -> bool:
    ok = (git("-C", str(DERAINDROP), "rev-parse", "HEAD") == COMMIT_VENDOR
          and not git("-C", str(DERAINDROP), "status", "--porcelain", "--untracked-files=no"))
    lock = commits_atuais().get("deraindrop")
    return ok and lock == COMMIT_VENDOR


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--conjunto", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens de chuva: smoke")
    p.add_argument("--imagens", nargs="+", default=None, help="so estas (nome do arquivo .jpg): smoke")
    p.add_argument("--importar", type=Path, default=None, help="pasta de saida do Colab (run_id/ com PNG e manifest_colab.json)")
    args = p.parse_args()

    ausentes = verificar()
    if ausentes:
        raise SystemExit("Caminhos externos faltando:\n  " + "\n  ".join(map(str, ausentes)))
    smoke = args.limite is not None or args.imagens is not None
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    vendor_ok = checar_vendor()
    if not smoke and (alterado or not vendor_ok):
        raise SystemExit("codigo com alteracao nao comitada, ou vendor/deraindrop/lock fora do commit fixado: "
                         "corrija antes da execucao de verdade")

    arquivo_conjunto = CONJUNTOS / f"{args.conjunto}.csv"
    with open(arquivo_conjunto, encoding="utf-8") as f:
        linhas = [l for l in csv.DictReader(f) if l["grupo"] == GRUPO]
    if args.imagens:
        linhas = [l for l in linhas if l["file_name"] in set(args.imagens)]
        assert len(linhas) == len(args.imagens), "imagem fora do grupo chuva do conjunto"
    elif args.limite:
        linhas = linhas[:args.limite]

    if args.importar:
        return importar(args.importar, arquivo_conjunto, linhas, alterado, vendor_ok, smoke)

    run_id = f"{datetime.now():%Y%m%d-%H%M}-deraindrop-{args.conjunto}"
    pasta = (SMOKE if smoke else RESULTADOS_DERAINING) / run_id
    saida = DERAINING / run_id
    pasta.mkdir(parents=True, exist_ok=False)  # execucao existente nunca e' sobrescrita
    saida.mkdir(parents=True, exist_ok=False)

    baixar_prioridade()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    modelo = carregar_gerador(DERAINDROP, "cpu")
    manifest = manifest_base(run_id, smoke, arquivo_conjunto, len(linhas), alterado, vendor_ok)
    manifest.update({"origem": "local", "carga_modelo_s": round(time.perf_counter() - t0, 1), "duracao_s": None,
                     "hardware": f"{platform.processor()}, {os.cpu_count()} threads, {torch.get_num_threads()} usadas "
                                 f"pelo torch, dispositivo cpu"})
    gravar_manifest(pasta, manifest)

    tempos, t_inicio = [], time.perf_counter()
    for k, linha in enumerate(linhas, 1):
        bgr = cv2.imread(str(imagens() / linha["file_name"]))
        if bgr is None:
            raise FileNotFoundError(linha["file_name"])
        t = time.perf_counter()
        limpa = derain(modelo, bgr, "cpu")
        tempos.append(time.perf_counter() - t)
        assert limpa.shape == bgr.shape
        if not cv2.imwrite(str(saida / f"{Path(linha['file_name']).stem}.png"), limpa):
            raise OSError(linha["file_name"])
        if k % 10 == 0 or k == len(linhas):
            print(f"  {k}/{len(linhas)} imagens, {statistics.median(tempos):.2f} s por imagem (mediana)", flush=True)

    manifest.update({
        "status": "concluida",
        "duracao_s": round(time.perf_counter() - t_inicio, 1),
        "tempo_por_imagem_s": {"mediana": round(statistics.median(tempos), 3), "media": round(statistics.mean(tempos), 3),
                               "primeira": round(tempos[0], 3), "todas": [round(t, 3) for t in tempos] if len(tempos) <= 10 else None},
        "imagens": [l["file_name"] for l in linhas],
    })
    gravar_manifest(pasta, manifest)
    print(f"\n{run_id}: {len(linhas)} imagens em {manifest['duracao_s'] / 60:.1f} min")
    print(f"manifest: {pasta.relative_to(REPO)}\nimagens:  {saida}")
    return 0


def importar(origem: Path, arquivo_conjunto: Path, linhas: list[dict], alterado: bool, vendor_ok: bool,
             smoke: bool = False) -> int:
    """Saida do Colab -> 100k_deraining/<run_id> e resultados/deraining/<run_id>/manifest.json, conferidos."""
    mc = json.loads((origem / "manifest_colab.json").read_text(encoding="utf-8"))
    run_id = mc["run_id"]
    assert mc["peso_sha256"] == PESO_SHA256 and mc["commit_vendor"]["deraindrop"] == COMMIT_VENDOR, "peso ou commit do vendor diferem"
    assert mc["n_imagens"] == mc["n_esperado"] == len(linhas), f"o Colab fez {mc['n_imagens']} de {mc['n_esperado']}; o conjunto tem {len(linhas)}"
    esperados = {f"{Path(l['file_name']).stem}.png" for l in linhas}
    assert set(mc["saida_png_sha256"]) == esperados, "a lista de imagens do Colab nao bate com a do conjunto"
    for nome, h in mc["saida_png_sha256"].items():
        assert sha256(origem / nome) == h, f"{nome}: sha256 diferente do manifest_colab (arquivo corrompido no download?)"
    # tamanho igual ao da entrada original
    for l in linhas:
        a, b = cv2.imread(str(imagens() / l["file_name"])), cv2.imread(str(origem / f"{Path(l['file_name']).stem}.png"))
        assert a is not None and b is not None and a.shape == b.shape, f"{l['file_name']}: tamanho diferente da entrada"
    pasta, saida = (SMOKE if smoke else RESULTADOS_DERAINING) / run_id, DERAINING / run_id
    pasta.mkdir(parents=True, exist_ok=False)
    saida.mkdir(parents=True, exist_ok=False)
    for nome in esperados:
        shutil.copy2(origem / nome, saida / nome)
    manifest = manifest_base(run_id, smoke, arquivo_conjunto, len(linhas), alterado, vendor_ok)
    manifest.update({
        "status": "concluida", "origem": "colab",
        "data": mc["data"],
        "hardware": mc["hardware"], "bibliotecas": mc["bibliotecas"] | {"nucleo_sha256": mc["nucleo_sha256"]},
        "duracao_s": mc["duracao_s_sessao"], "tempo_por_imagem_s": mc["tempo_por_imagem_s"],
        "imagens_ja_feitas_em_sessao_anterior": mc["imagens_ja_feitas_em_sessao_anterior"],
        "manifest_colab": "manifest_colab.json (copia ao lado deste, com o sha256 de cada PNG)",
        "imagens": [l["file_name"] for l in linhas],
    })
    shutil.copy2(origem / "manifest_colab.json", pasta / "manifest_colab.json")
    gravar_manifest(pasta, manifest)
    print(f"importado {run_id}: {len(linhas)} PNG conferidos (sha256 e tamanho)\nmanifest: {pasta.relative_to(REPO)}\nimagens: {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
