"""Pacote do LocateAnything para o Colab: as 24 folhas dos casos extremos ou um conjunto.

Sem --conjunto, le a lista em casos_extremos.csv (folhas_casos.py). Com
--conjunto, pega todas as imagens do conjunto congelado, chuva e controle.
Grava em FINETUNE/colab/, a pasta que sobe inteira para o Google Drive:

    <nome>.zip    as imagens originais do val, sem reduzir nem recomprimir
    <nome>.json   imagem, grupo (e folha e estrato, nas folhas) de cada uma, com o
                  sha256 de cada imagem e do zip, com que o notebook confere o upload

O nome e' sondagem_casos nas folhas e locate_<conjunto> num conjunto. Nada daqui
entra no repositorio: sao imagens do BDD100K.

    python experimentos/dados/pacote_sondagem.py
    python experimentos/dados/pacote_sondagem.py --conjunto pareado_completo_3para1
"""

import argparse
import csv
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, FINETUNE, REPO, SPLIT_AVALIACAO, imagens, tabela  # noqa: E402
from deteccao.avaliar import git, sha256  # noqa: E402

CASOS = "pareado_completo_3para1"  # conjunto de onde sairam as folhas
PACOTE = FINETUNE / "colab"
N_FOLHAS = 24


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--conjunto", default=None, help="nome do CSV em resultados/conjuntos; sem ele, as 24 folhas")
    args = p.parse_args()

    if args.conjunto:
        origem_lista = CONJUNTOS / f"{args.conjunto}.csv"
        raiz = f"locate_{args.conjunto}"  # nome do pacote e pasta dentro do zip
    else:
        origem_lista = tabela("casos_extremos.csv", CASOS)
        raiz = "sondagem_casos"
    with open(origem_lista, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if not args.conjunto:
        assert len(linhas) == N_FOLHAS, f"{len(linhas)} folhas em {origem_lista}, esperado {N_FOLHAS}"
    zip_ = PACOTE / f"{raiz}.zip"
    destino = PACOTE / f"{raiz}.json"
    for existente in (zip_, destino):
        if existente.exists():
            raise SystemExit(f"{existente} ja existe: apague antes de refazer o pacote")

    lista = []
    with zipfile.ZipFile(zip_, "w", zipfile.ZIP_STORED) as zf:  # JPEG nao comprime
        for c in linhas:
            origem = imagens(SPLIT_AVALIACAO) / c["file_name"]
            zf.write(origem, f"{raiz}/{c['file_name']}")
            item = {"file_name": c["file_name"], "image_id": int(c["image_id"]), "grupo": c["grupo"]}
            if not args.conjunto:
                item = {"folha": int(c["folha"]), **item, "estrato": c["estrato"]}
            lista.append({**item, "sha256": sha256(origem)})

    manifest = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).resolve().relative_to(REPO).as_posix(),
        "commit_codigo": git("rev-parse", "HEAD"),
        "nome": raiz,
        "origem": f"{origem_lista.relative_to(REPO).as_posix()} (sha256 {sha256(origem_lista)})",
        "split": SPLIT_AVALIACAO,
        "n_imagens": len(lista),
        "pacote": {"arquivo": zip_.name, "bytes": zip_.stat().st_size, "sha256": sha256(zip_), "raiz": raiz},
        "imagens": lista,
    }
    destino.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(lista)} imagens, {zip_.stat().st_size / 2**20:.1f} MiB em {zip_}")
    print(f"lista em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
