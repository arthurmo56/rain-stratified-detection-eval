"""Monta a lista de chuva e o grupo de controle em tempo claro pareado.

O controle e' requisito do desenho. Sem ele, efeito de cena vira efeito de
chuva. O pareamento e' por scene e timeofday, que sao os dois atributos que
mais mudam a dificuldade de deteccao e que o BDD100K ja anota.

Isto e' necessario porque, na val, 61% das imagens claras sao noturnas contra
39% das de chuva. Comparar os totais faria o grupo claro parecer pior do que
e', encolhendo a distancia e subestimando o custo da chuva.

O pareamento e' de grupo, nao de par: nao existe a mesma rua com e sem chuva no
BDD100K. O que se iguala e' a composicao do conjunto.

As noturnas entram na amostra, entao o conjunto principal e' o completo; o
diurno e' gerado so para conferencia. O pareado_completo_3para1 tem tres
imagens claras por imagem de chuva, com a mesma composicao. O pareado_completo
1 para 1 continua sendo gerado, porque ha runs feitas nele.

    python experimentos/dados/montar_conjuntos.py
"""

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, REPO, SEED, SPLIT_AVALIACAO, labels_coco  # noqa: E402

import json  # noqa: E402

SAIDA = CONJUNTOS
COLUNAS = ["grupo", "image_id", "file_name", "weather", "scene", "timeofday"]


def gravar(caminho: Path, linhas: list[dict]) -> None:
    # LF, como o git entrega (.gitattributes): o sha256 do conjunto vai no
    # manifest de cada run e tem que bater em qualquer maquina
    with caminho.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS, lineterminator="\n")
        w.writeheader()
        for l in linhas:
            w.writerow({k: l[k] for k in COLUNAS})


def parear(chuva: list[dict], claro: list[dict], seed: int, razao: int = 1) -> tuple[list, list, Counter]:
    """Iguala a composicao (scene, timeofday) dos dois grupos, com `razao`
    imagens claras para cada imagem de chuva.

    Quando uma celula nao tem `razao` imagens claras para cada imagem de chuva,
    a chuva e' cortada para o que a celula comporta. Manter chuva sem
    contraparte reintroduziria o desequilibrio que o pareamento existe para
    remover. O corte e' devolvido para ser relatado, nunca escondido.
    """
    rng = random.Random(seed)
    claro_por_celula = defaultdict(list)
    for img in claro:
        claro_por_celula[(img["scene"], img["timeofday"])].append(img)
    for lista in claro_por_celula.values():
        lista.sort(key=lambda i: i["file_name"])   # ordem estavel antes do sorteio

    chuva_por_celula = defaultdict(list)
    for img in chuva:
        chuva_por_celula[(img["scene"], img["timeofday"])].append(img)

    saida_chuva, saida_controle, deficit = [], [], Counter()
    for celula, imgs_chuva in sorted(chuva_por_celula.items(), key=lambda x: str(x[0])):
        disponivel = claro_por_celula.get(celula, [])
        n = min(len(imgs_chuva), len(disponivel) // razao)
        if n < len(imgs_chuva):
            deficit[celula] = len(imgs_chuva) - n

        imgs_chuva = sorted(imgs_chuva, key=lambda i: i["file_name"])
        saida_chuva.extend(imgs_chuva[:n] if n == len(imgs_chuva) else rng.sample(imgs_chuva, n))
        saida_controle.extend(rng.sample(disponivel, n * razao))

    return saida_chuva, saida_controle, deficit


def montar(imagens: list[dict], nome: str, filtro_hora, razao: int = 1) -> None:
    chuva = [i for i in imagens if i["weather"] == "rainy" and filtro_hora(i["timeofday"])]
    claro = [i for i in imagens if i["weather"] == "clear" and filtro_hora(i["timeofday"])]

    pareado_chuva, pareado_controle, deficit = parear(chuva, claro, SEED, razao)

    for img in pareado_chuva:
        img["grupo"] = "chuva"
    for img in pareado_controle:
        img["grupo"] = "controle"

    destino = SAIDA / f"pareado_{nome}.csv"
    gravar(destino, pareado_chuva + pareado_controle)

    print(f"\n=== {nome} ===")
    print(f"  chuva disponivel: {len(chuva)}   pareado: {len(pareado_chuva)}")
    print(f"  controle sorteado do pool de {len(claro)} imagens claras: {len(pareado_controle)}")
    if deficit:
        perdidas = sum(deficit.values())
        print(f"  celulas sem contraparte clara suficiente, {perdidas} imagem(ns) de chuva fora:")
        for celula, n in deficit.items():
            print(f"     {celula}: faltaram {n}")
    print(f"  -> {destino.relative_to(REPO)}")

    # conferencia: a composicao dos dois grupos tem que ser identica, na razao pedida
    comp = lambda g: Counter((i["scene"], i["timeofday"]) for i in g)
    if Counter({c: n * razao for c, n in comp(pareado_chuva).items()}) == comp(pareado_controle):
        print(f"  composicao (scene, timeofday) identica nos dois grupos, {razao} para 1: ok")
    else:
        print("  ATENCAO: composicao diferente entre os grupos")

    hora = lambda g: Counter(i["timeofday"] for i in g)
    print(f"  hora do dia: {dict(hora(pareado_chuva))}")


def main() -> int:
    doc = json.loads(labels_coco(SPLIT_AVALIACAO).read_text(encoding="utf-8"))
    # no COCO a chave e' "id"; aqui vira "image_id" para o CSV ficar autoexplicativo
    for img in doc["images"]:
        img["image_id"] = img["id"]
    imagens = [i for i in doc["images"] if i["timeofday"] not in (None, "undefined")]
    SAIDA.mkdir(parents=True, exist_ok=True)

    # lista completa de chuva, para a anotacao de tipo de degradacao
    chuva_total = [dict(i, grupo="chuva") for i in doc["images"] if i["weather"] == "rainy"]
    gravar(SAIDA / "chuva_val_completo.csv", chuva_total)
    print(f"chuva na val (tudo, base da anotacao): {len(chuva_total)} imagens"
          f"  -> resultados/conjuntos/chuva_val_completo.csv")

    montar(imagens, "completo", lambda t: True)
    montar(imagens, "diurno", lambda t: t == "daytime")
    montar(imagens, "completo_3para1", lambda t: True, razao=3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
