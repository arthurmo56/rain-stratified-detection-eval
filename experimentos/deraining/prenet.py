"""Roda o PReNet (Ren et al., CVPR 2019) nas imagens de chuva de um conjunto.

O deraining e' pre-processamento: roda uma vez e os tres detectores
reaproveitam a saida. So o grupo chuva passa pelo PReNet. O controle
em tempo claro segue com a imagem original, porque a pergunta e' se o
deraining aproxima a chuva do tempo claro.

Peso: o modelo principal do artigo (PReNet, 6 estagios) treinado no Rain12600
de Fu et al. (2017), que o repositorio dos autores chama de Rain1400.
O codigo e' o de vendor/prenet, no commit fixado. Leitura, normalizacao
e gravacao seguem o test_PReNet.py dos autores, so que em CPU.

As imagens saem em PNG, sem nova compressao, em 100k_deraining/<run_id>/, fora
do repositorio (o BDD100K nao pode ser redistribuido). O manifest vai para
resultados/deraining/<run_id>/, ou para resultados/smoke/ com --limite.

    python experimentos/deraining/prenet.py --conjunto pareado_completo_3para1 --limite 20   (smoke)
    python experimentos/deraining/prenet.py --conjunto pareado_completo_3para1

Depois, os detectores na saida:

    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --deraining <run_id>
"""

import argparse
import csv
import importlib.util
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import (CODIGO_RUN, CONJUNTOS, DERAINING, REPO,  # noqa: E402
                             RESULTADOS_DERAINING, SEED, SMOKE, SPLIT_AVALIACAO, VENDOR,
                             imagens, verificar)
from config.setup_vendor import commits_atuais  # noqa: E402
from deteccao.inferir import git, gravar_manifest, sha256  # noqa: E402
from deteccao.rodar import baixar_prioridade  # noqa: E402

PRENET = VENDOR / "prenet"
PESO = PRENET / "logs" / "Rain1400" / "PReNet6" / "net_latest.pth"
ESTAGIOS = 6
GRUPO = "chuva"


def carregar_modelo() -> torch.nn.Module:
    # Pelo arquivo, e nao pelo sys.path: vendor/prenet tem modulos de nome
    # generico (utils, datasets) que poderiam esconder outros.
    spec = importlib.util.spec_from_file_location("prenet_networks", PRENET / "networks.py")
    networks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(networks)
    modelo = networks.PReNet(ESTAGIOS, use_GPU=False)
    modelo.load_state_dict(torch.load(PESO, map_location="cpu", weights_only=True))
    return modelo.eval()


def derain(modelo: torch.nn.Module, bgr: np.ndarray) -> np.ndarray:
    """Uma imagem BGR uint8 -> BGR uint8, como o test_PReNet.py dos autores."""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
    x = torch.from_numpy(np.float32(rgb) / 255.)[None]
    with torch.no_grad():
        saida, _ = modelo(x)
        saida = torch.clamp(saida, 0., 1.)
    # np.uint8 trunca, como no original
    return np.ascontiguousarray(np.uint8(255 * saida.numpy().squeeze()).transpose(1, 2, 0)[:, :, ::-1])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--conjunto", required=True, help="nome do CSV em resultados/conjuntos, sem extensao")
    p.add_argument("--threads", type=int, default=6, help="threads do torch; o resto fica para a maquina")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens de chuva: smoke test")
    args = p.parse_args()

    ausentes = verificar()
    if ausentes:
        raise SystemExit("Caminhos externos faltando:\n  " + "\n  ".join(map(str, ausentes)))

    smoke = args.limite is not None
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    vendor = commits_atuais()
    vendor_ok = (git("-C", str(PRENET), "rev-parse", "HEAD") == vendor.get("prenet")
                 and not git("-C", str(PRENET), "status", "--porcelain", "--untracked-files=no"))
    if not smoke and (alterado or not vendor_ok):
        raise SystemExit("codigo com alteracao nao comitada, ou vendor/prenet fora do commit fixado: "
                         "corrija antes da execucao de verdade")

    arquivo_conjunto = CONJUNTOS / f"{args.conjunto}.csv"
    with open(arquivo_conjunto, encoding="utf-8") as f:
        linhas = [l for l in csv.DictReader(f) if l["grupo"] == GRUPO]
    if args.limite:
        linhas = linhas[:args.limite]

    run_id = f"{datetime.now():%Y%m%d-%H%M}-prenet-{args.conjunto}"
    pasta = (SMOKE if smoke else RESULTADOS_DERAINING) / run_id
    saida = DERAINING / run_id
    pasta.mkdir(parents=True, exist_ok=False)  # execucao existente nunca e' sobrescrita
    saida.mkdir(parents=True, exist_ok=False)

    baixar_prioridade()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    modelo = carregar_modelo()
    carga_s = time.perf_counter() - t0

    manifest = {
        "run_id": run_id,
        "data": datetime.now().isoformat(timespec="seconds"),
        "status": "em_execucao",
        "smoke_test": smoke,
        "metodo": "prenet",
        "peso": str(PESO.relative_to(PRENET)).replace("\\", "/"),
        "peso_sha256": sha256(PESO),
        "peso_treino": "Rain12600 (Fu et al., 2017): rastro sintetico em 14 direcoes e tamanhos",
        "estagios": ESTAGIOS,
        "aplicado_ao_grupo": GRUPO,
        "dataset": "BDD100K",
        "split": SPLIT_AVALIACAO,
        "subconjunto": arquivo_conjunto.name,
        "subconjunto_sha256": sha256(arquivo_conjunto),
        "n_imagens": len(linhas),
        "saida": f"{DERAINING.name}/{run_id}, PNG com o nome da imagem original",
        "seed": SEED,
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "commit_vendor": vendor,
        "vendor_no_commit_fixado": vendor_ok,
        "bibliotecas": {"python": platform.python_version(), "torch": torch.__version__,
                        "opencv-python": cv2.__version__, "numpy": np.__version__},
        "hardware": f"{platform.processor()}, {os.cpu_count()} threads, {torch.get_num_threads()} usadas "
                    f"pelo torch, dispositivo cpu",
        "carga_modelo_s": round(carga_s, 1),
        "duracao_s": None,
    }
    gravar_manifest(pasta, manifest)

    tempos = []
    t_inicio = time.perf_counter()
    for k, linha in enumerate(linhas, 1):
        caminho = imagens() / linha["file_name"]
        bgr = cv2.imread(str(caminho))
        if bgr is None:
            raise FileNotFoundError(f"nao consegui ler {caminho}")
        t = time.perf_counter()
        limpa = derain(modelo, bgr)
        tempos.append(time.perf_counter() - t)
        if not cv2.imwrite(str(saida / f"{Path(linha['file_name']).stem}.png"), limpa):
            raise OSError(f"nao consegui gravar a saida de {linha['file_name']}")
        if k % 10 == 0 or k == len(linhas):
            print(f"  {k}/{len(linhas)} imagens, {statistics.median(tempos):.2f} s por imagem (mediana)",
                  flush=True)

    manifest.update({
        "status": "concluida",
        "duracao_s": round(time.perf_counter() - t_inicio, 1),
        "tempo_por_imagem_s": {"mediana": round(statistics.median(tempos), 3),
                               "media": round(statistics.mean(tempos), 3),
                               "primeira": round(tempos[0], 3)},
    })
    gravar_manifest(pasta, manifest)
    print(f"\n{run_id}: {len(linhas)} imagens em {manifest['duracao_s'] / 60:.1f} min")
    print(f"manifest: {pasta.relative_to(REPO)}")
    print(f"imagens:  {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
