"""Conta as imagens do BDD100K por split, clima e periodo do dia, e as caixas
da val por classe.

Existe para que os numeros da base citados no artigo saiam de uma tabela em
resultados/, e nao de saida de terminal. As imagens saem dos atributos
de cada JSON Scalabel; as caixas saem do COCO da val, ja sem as 52 de area zero.

    python experimentos/dados/composicao_base.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import SPLIT_AVALIACAO, TABELAS, labels, labels_coco  # noqa: E402

SPLITS = ["train", "val", "test"]
DESTINO = TABELAS / "composicao_base.csv"
DESTINO_CLASSES = TABELAS / f"caixas_por_classe_{SPLIT_AVALIACAO}.csv"


def caixas_por_classe() -> None:
    doc = json.loads(labels_coco(SPLIT_AVALIACAO).read_text(encoding="utf-8"))
    nome = {c["id"]: c["name"] for c in doc["categories"]}
    contagem = Counter(nome[a["category_id"]] for a in doc["annotations"])
    with DESTINO_CLASSES.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["classe", "n_caixas"])
        w.writerows(contagem.most_common())
    print(f"{SPLIT_AVALIACAO}: {sum(contagem.values())} caixas -> {DESTINO_CLASSES}")


def main() -> int:
    contagem = Counter()
    for split in SPLITS:
        for arquivo in labels(split).glob("*.json"):
            att = json.loads(arquivo.read_text(encoding="utf-8")).get("attributes") or {}
            contagem[(split, att.get("weather", "undefined"), att.get("timeofday", "undefined"))] += 1

    TABELAS.mkdir(parents=True, exist_ok=True)
    with DESTINO.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "weather", "timeofday", "n_imagens"])
        for chave in sorted(contagem):
            w.writerow([*chave, contagem[chave]])

    for split in SPLITS:
        print(f"{split}: {sum(n for (s, _, _), n in contagem.items() if s == split)} imagens")
    print(f"-> {DESTINO}")

    caixas_por_classe()
    return 0


if __name__ == "__main__":
    sys.exit(main())
