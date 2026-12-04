"""Monta o pareado_3para1_sem_descarte: o 3 para 1 sem as imagens de chuva descartadas na anotacao.

A anotacao (arthur.csv) descartou 105 das 730 imagens de chuva do
pareado_completo_3para1: sem sinal de chuva ou inutilizaveis (criterios.md). O
grupo de chuva fica com as 625 anotadas com algum sinal. O controle e' sorteado
de novo dentro das 2.190 claras do proprio 3 para 1, com 3 imagens por imagem
de chuva em cada celula de scene e timeofday, semente 42. Como o controle sai
de imagens que ja tem run, nenhum detector roda de novo: as tabelas recortam as
runs do 3 para 1 por este conjunto (avaliar.recortar).

Grava resultados/conjuntos/pareado_3para1_sem_descarte.csv. Nao sobrescreve.

    python experimentos/dados/montar_sem_descarte.py
"""

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CONJUNTOS, REPO, SEED  # noqa: E402
from dados.montar_conjuntos import gravar  # noqa: E402
from deteccao.avaliar_tipos import ler_rotulos  # noqa: E402

ORIGEM = "pareado_completo_3para1.csv"
NOME = "pareado_3para1_sem_descarte.csv"
RAZAO = 3


def main() -> int:
    destino = CONJUNTOS / NOME
    if destino.exists():
        raise SystemExit(f"{destino} ja existe: o conjunto e' congelado, nao se monta de novo")
    with open(CONJUNTOS / ORIGEM, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    rotulos = ler_rotulos(ANOTACAO / "arthur.csv")

    chuva = [l for l in linhas if l["grupo"] == "chuva"]
    sem_rotulo = [l["image_id"] for l in chuva if int(l["image_id"]) not in rotulos]
    if sem_rotulo:
        raise SystemExit(f"{len(sem_rotulo)} imagens de chuva sem anotacao: o descarte supoe as 730 anotadas")
    ficam = [l for l in chuva if not rotulos[int(l["image_id"])]["descartar"]]

    celula = lambda l: (l["scene"], l["timeofday"])  # noqa: E731
    pool = defaultdict(list)
    for l in linhas:
        if l["grupo"] == "controle":
            pool[celula(l)].append(l)
    rng = random.Random(SEED)
    controle = []
    for c, n in sorted(Counter(map(celula, ficam)).items()):
        disponivel = sorted(pool[c], key=lambda l: l["file_name"])  # ordem estavel antes do sorteio
        if len(disponivel) < RAZAO * n:
            raise SystemExit(f"celula {c}: {len(disponivel)} claras para {n} de chuva")
        controle.extend(rng.sample(disponivel, RAZAO * n))

    composicao = lambda g: Counter(map(celula, g))  # noqa: E731
    if Counter({c: RAZAO * n for c, n in composicao(ficam).items()}) != composicao(controle):
        raise SystemExit("composicao de scene e timeofday diferente entre os grupos")
    gravar(destino, ficam + controle)
    print(f"chuva: {len(chuva)} no {ORIGEM}, {len(chuva) - len(ficam)} descartadas, {len(ficam)} ficam")
    print(f"controle: {len(controle)} sorteadas das {len(linhas) - len(chuva)} claras, {RAZAO} para 1 por celula")
    print(f"  -> {destino.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
