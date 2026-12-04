"""Figura 2 do artigo: um exemplo de cada estrato de degradacao.

Quatro imagens de chuva das 625, lado a lado, sem caixa e sem texto: so nevoa,
so gota, combinacao (nevoa e gota) e sem tipo. O nome de cada estrato vai na
legenda do .tex, entao a mesma imagem serve as versoes do texto em portugues e
em ingles.

O estrato de cada imagem e' conferido na anotacao (arthur.csv) com a mesma
regra das tabelas (`estrato_exclusivo`), e cada imagem tem de estar no grupo de
chuva do conjunto das 625. As imagens sairam das folhas dos casos extremos
(resultados/figuras/casos_extremos/). A do so nevoa tem a marca de duvida na
anotacao; o rotulo final e' so nevoa. O uso de imagem do BDD100K no artigo
depende da licenca.

    python experimentos/dados/figura_estratos.py
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, ARTIGO, CONJUNTOS, imagens  # noqa: E402
from deteccao.avaliar_tipos import TIPOS, estrato_exclusivo  # noqa: E402

EXEMPLOS = (  # ordem da figura, da esquerda para a direita
    ("so_nevoa", "c9bdd74a-9dc0ad2e.jpg"),    # folha 13
    ("so_gota", "c038cdca-4df5e979.jpg"),     # folha 04
    ("combinacao", "b9d34460-eb5b8d34.jpg"),  # folha 02
    ("sem_tipo", "bf1af4ce-dcf62242.jpg"),    # folha 08
)
PAINEL = (800, 450)  # largura e altura de cada imagem na figura
VAO = 12  # pixels brancos entre as imagens


def conferir() -> None:
    with open(ANOTACAO / "arthur.csv", encoding="utf-8") as f:
        rotulos = {l["file_name"]: l for l in csv.DictReader(f)}
    with open(CONJUNTOS / "pareado_3para1_sem_descarte.csv", encoding="utf-8") as f:
        chuva = {l["file_name"] for l in csv.DictReader(f) if l["grupo"] == "chuva"}
    for estrato, arquivo in EXEMPLOS:
        r = rotulos[arquivo]
        visto = estrato_exclusivo({t: r[t] == "1" for t in TIPOS})
        if visto != estrato or r["descartar"] == "1" or arquivo not in chuva:
            raise SystemExit(f"{arquivo}: anotacao diz {visto}, descartar={r['descartar']}, "
                             f"nas 625: {arquivo in chuva}")


def main() -> int:
    conferir()
    paineis = []
    for _, arquivo in EXEMPLOS:
        img = cv2.imread(str(imagens("val") / arquivo))
        if img is None:
            raise SystemExit(f"nao consegui ler {arquivo}")
        paineis.append(cv2.resize(img, PAINEL, interpolation=cv2.INTER_AREA))
    vao = np.full((PAINEL[1], VAO, 3), 255, np.uint8)
    linha = [paineis[0]]
    for p in paineis[1:]:
        linha += [vao, p]
    saida = ARTIGO / "figuras" / "estratos_exemplos.jpg"
    saida.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(saida), np.hstack(linha), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(" | ".join(f"{e} {a}" for e, a in EXEMPLOS))
    print(saida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
