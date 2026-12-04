"""Monta o conjunto de chuva do train em que se escolhe o valor dos filtros.

O val e' o conjunto de teste do estudo: escolher o desvio do gaussiano ou a
janela da mediana olhando nele seria ajustar no teste. A escolha e' feita em
500 imagens de chuva sorteadas do train (semente 42), que nenhum modelo viu: os
fine-tunes treinaram so no tempo claro e os pesos COCO nunca viram o
BDD100K. Ficam de fora as imagens sem timeofday, como no pareamento do val.

Grava o conjunto em resultados/conjuntos/treino_chuva_varredura.csv, com o
grupo "chuva", e a verdade em COCO so dessas imagens, fora do repositorio
(config.caminhos.labels_coco), com o id que a imagem teria no train inteiro.
Confere a conversao caixa por caixa contra o Scalabel. Nao sobrescreve nada.

    python experimentos/dados/montar_varredura.py
"""

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, LABELS_COCO, RAINY_INDEX, REPO, SEED, labels_coco  # noqa: E402
from dados.montar_conjuntos import gravar  # noqa: E402
from dados.scalabel_para_coco import conferir, converter  # noqa: E402

NOME = "treino_chuva_varredura"
N_IMAGENS = 500


def main() -> int:
    destino = CONJUNTOS / f"{NOME}.csv"
    verdade = labels_coco("train", NOME)
    for arquivo in (destino, verdade):
        if arquivo.exists():
            raise SystemExit(f"{arquivo} ja existe: o conjunto e' congelado, nao se monta de novo")

    with open(RAINY_INDEX, encoding="utf-8") as f:
        chuva = sorted((l["name"] for l in csv.DictReader(f)
                        if l["split"] == "train" and l["weather"] == "rainy"
                        and l["timeofday"] not in ("", "undefined")))
    nomes = set(random.Random(SEED).sample(chuva, N_IMAGENS))
    print(f"chuva no train com timeofday: {len(chuva)}; sorteadas: {len(nomes)}")

    coco = converter("train", nomes=nomes)
    avisos, fora = coco.pop("_avisos"), coco.pop("_fora_da_taxonomia")
    if conferir(coco, "train"):
        raise SystemExit("a conversao divergiu do Scalabel: nada gravado")
    if {i["weather"] for i in coco["images"]} != {"rainy"}:
        raise SystemExit("o rainy_index.csv nao bate com os rotulos: imagem sem weather rainy")

    LABELS_COCO.mkdir(parents=True, exist_ok=True)
    verdade.write_text(json.dumps(coco), encoding="utf-8")
    gravar(destino, [{**i, "grupo": "chuva", "image_id": i["id"]} for i in coco["images"]])
    print(f"  imagens: {len(coco['images'])}   caixas: {len(coco['annotations'])}   avisos: {avisos or 'nenhum'}")
    print(f"  -> {destino.relative_to(REPO)}")
    print(f"  -> {verdade}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
