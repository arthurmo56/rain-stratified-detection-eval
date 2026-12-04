"""Figuras da mascara de nitidez nas folhas dos casos extremos.

Cada figura tem tres colunas: a imagem original, a imagem com o filtro e o que
o filtro somou (cinza medio e' zero; claro e escuro sao o realce, ampliado 4
vezes para aparecer). Em cima, a imagem inteira; embaixo, um recorte ampliado
com pixel cru (vizinho mais proximo, sem suavizar), para nao confundir o
realce do filtro com o da ampliacao.

O recorte e' escolhido sozinho: a janela onde o filtro mais mexeu, entre as
que contem o centro de um objeto medio ou grande da verdade. Assim ele cai
sobre a borda de um objeto, e nao sobre o capo ou o ceu.

As folhas padrao sao as de chuva com mais objetos medios e grandes sem caixa
em cada estrato, mais a 04, marcada como o melhor exemplo na leitura dos casos
extremos (resultados/casos_extremos/leitura_arthur.md). As figuras tem imagens
do BDD100K e ficam fora do git.

    python experimentos/dados/figura_nitidez.py
    python experimentos/dados/figura_nitidez.py --folhas 4 9 12
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import FIGURAS, TABELAS, base  # noqa: E402
from deteccao import filtros  # noqa: E402

FOLHAS = (4, 5, 6, 9, 10, 13, 14, 17, 18)
CASOS = TABELAS / "pareado_completo_3para1" / "casos_extremos.csv"
SAIDA = FIGURAS / "nitidez"
PAINEL = (640, 360)  # largura e altura de cada painel
JANELA = (256, 144)  # recorte na imagem original, ampliado 2,5 vezes no painel
PASSO = 16
AMPLIA_DIFERENCA = 4
AREA_MEDIA = 32 ** 2  # limite do pycocotools entre pequeno e medio


def escolher_recorte(diferenca: np.ndarray, caixas: list[list[float]]) -> tuple[int, int]:
    """Canto (x, y) da janela com mais realce entre as que contem o centro de um objeto medio ou grande."""
    altura, largura = diferenca.shape
    jw, jh = JANELA
    integral = cv2.integral(np.abs(diferenca).astype(np.float64))
    centros = [(x + w / 2, y + h / 2) for x, y, w, h in caixas if w * h >= AREA_MEDIA]
    melhor, canto = -1.0, ((largura - jw) // 2, (altura - jh) // 2)
    for y in range(0, altura - jh + 1, PASSO):
        for x in range(0, largura - jw + 1, PASSO):
            if not any(x <= cx < x + jw and y <= cy < y + jh for cx, cy in centros):
                continue
            soma = integral[y + jh, x + jw] - integral[y, x + jw] - integral[y + jh, x] + integral[y, x]
            if soma > melhor:
                melhor, canto = soma, (x, y)
    return canto


def rotular(painel: np.ndarray, texto: str) -> np.ndarray:
    cv2.rectangle(painel, (0, 0), (12 + 11 * len(texto), 26), (0, 0, 0), -1)
    cv2.putText(painel, texto, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return painel


def figura(original: np.ndarray, caixas: list[list[float]]) -> np.ndarray:
    filtrada = filtros.aplicar(original, "nitidez", None)
    y = lambda m: cv2.cvtColor(m, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.int16)  # noqa: E731
    diferenca = y(filtrada) - y(original)
    mapa = np.clip(128 + AMPLIA_DIFERENCA * diferenca, 0, 255).astype(np.uint8)
    mapa = cv2.cvtColor(mapa, cv2.COLOR_GRAY2BGR)

    x0, y0 = escolher_recorte(diferenca, caixas)
    jw, jh = JANELA
    imagens = (original, filtrada, mapa)
    nomes = ("original", "com nitidez", f"o que o filtro somou (x{AMPLIA_DIFERENCA})")

    cima, baixo = [], []
    for img, nome in zip(imagens, nomes):
        inteira = img.copy()
        cv2.rectangle(inteira, (x0, y0), (x0 + jw, y0 + jh), (0, 220, 255), 3)
        cima.append(rotular(cv2.resize(inteira, PAINEL, interpolation=cv2.INTER_AREA), nome))
        recorte = img[y0:y0 + jh, x0:x0 + jw]
        baixo.append(rotular(cv2.resize(recorte, PAINEL, interpolation=cv2.INTER_NEAREST), f"{nome}, recorte"))

    branco = lambda h, w: np.full((h, w, 3), 255, np.uint8)  # noqa: E731
    linha = lambda ps: np.hstack([ps[0], branco(PAINEL[1], 8), ps[1], branco(PAINEL[1], 8), ps[2]])  # noqa: E731
    return np.vstack([linha(cima), branco(8, 3 * PAINEL[0] + 16), linha(baixo)])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--folhas", nargs="+", type=int, default=list(FOLHAS), help="numeros das folhas dos casos extremos")
    args = p.parse_args()

    with open(CASOS, encoding="utf-8") as f:
        casos = {int(l["folha"]): l for l in csv.DictReader(f)}
    b = base("pareado_completo_3para1")
    verdade = json.loads(b["verdade"].read_text(encoding="utf-8"))
    caixas = {}
    for a in verdade["annotations"]:
        caixas.setdefault(a["image_id"], []).append(a["bbox"])

    SAIDA.mkdir(parents=True, exist_ok=True)
    for n in args.folhas:
        c = casos[n]
        original = cv2.imread(str(b["imagens"] / c["file_name"]))
        if original is None:
            raise FileNotFoundError(c["file_name"])
        destino = SAIDA / f"{n:02d}-{Path(c['file_name']).stem}.png"
        cv2.imwrite(str(destino), figura(original, caixas.get(int(c["image_id"]), [])))
        print(f"{n:02d} {c['estrato']:10} {c['timeofday']:9} {c['motivo']:45} -> {destino.name}")
    print(f"saida: {SAIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
