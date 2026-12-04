"""Figura 1 do artigo: as etapas do estudo, da base a comparacao.

Cinco blocos da esquerda para a direita: os dois grupos de imagens (chuva
anotada por tipo e controle de tempo claro pareado), os pre-processamentos, os
sete modelos, as medidas por imagem e a comparacao por bootstrap. Sem imagem do
BDD100K.

As contagens saem dos arquivos do projeto, nao do texto:
- imagens de chuva da validacao: `conjuntos/chuva_val_completo.csv`;
- chuva e controle depois do descarte: `conjuntos/pareado_3para1_sem_descarte.csv`;
- tamanho de cada estrato: `n_imagens_chuva` da `precisao_chuva_controle.csv` das 625.

Gera uma versao em portugues e outra em ingles (main.tex), em artigo/figuras/.

    python experimentos/dados/figura_pipeline.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ARTIGO, CONJUNTOS, TABELAS  # noqa: E402

TINTA, TINTA_2, BORDA = "#0b0b0b", "#52514e", "#8a8984"
FUNDO = {"chuva": "#e3eefb", "controle": "#f1f0ec", "etapa": "#ffffff"}


def milhar(n: int, idioma: str) -> str:
    return f"{n:,}".replace(",", "." if idioma == "pt" else ",")


def contar() -> dict:
    with open(CONJUNTOS / "chuva_val_completo.csv", encoding="utf-8") as f:
        total = sum(1 for _ in csv.DictReader(f))
    with open(CONJUNTOS / "pareado_3para1_sem_descarte.csv", encoding="utf-8") as f:
        grupos = Counter(r["grupo"] for r in csv.DictReader(f))
    with open(TABELAS / "pareado_3para1_sem_descarte" / "precisao_chuva_controle.csv", encoding="utf-8") as f:
        estratos = {r["recorte"]: int(r["n_imagens_chuva"]) for r in csv.DictReader(f)
                    if r["detector"] == "yolo11n" and r["preprocessamento"] == "nenhum"}
    if estratos["grupo"] != grupos["chuva"]:
        raise SystemExit(f"estratos somam {estratos['grupo']}, conjunto tem {grupos['chuva']}")
    return {"total": total, "chuva": grupos["chuva"], "controle": grupos["controle"], **estratos}


def textos(idioma: str, n: dict) -> dict:
    """Cada bloco e uma lista de secoes (titulo, corpo)."""
    m = lambda k: milhar(n[k], idioma)  # noqa: E731
    if idioma == "pt":
        return {
            "chuva": [("Chuva",
                       f"{m('total')} imagens da validação, anotadas\npor tipo; ficam {m('chuva')}:\n"
                       f"só gota {n['so_gota']}, sem tipo {n['sem_tipo']},\n"
                       f"combinação {n['combinacao']}, só névoa {n['so_nevoa']}")],
            "controle": [("Controle (tempo claro)",
                          "3 por imagem de chuva, com a mesma\n"
                          f"cena e período do dia: {m('controle')} imagens")],
            "deteccao": [("Pré-processamento",
                          "nenhum; PReNet e DeRaindrop, só na\nchuva; nitidez, gaussiano e mediana,\n"
                          "nos dois grupos"),
                         ("Sete modelos",
                          "YOLO11n, EfficientDet-D0 e Faster\nR-CNN, com pesos do COCO e com\n"
                          "ajuste fino no tempo claro, mais\no LocateAnything")],
            "analise": [("Medidas por imagem",
                         "mAP de sete classes; caixas finais\n(score a partir de 0,3): cobertura,\n"
                         "precisão e F1, por faixa de tamanho"),
                        ("Comparação",
                         "chuva menos controle, no grupo e em\ncada estrato, com intervalo de 95%\n"
                         f"por bootstrap de imagens\n({milhar(1000, idioma)} reamostras)")],
        }
    return {
        "chuva": [("Rain",
                   f"{m('total')} validation images, annotated\nby type; {m('chuva')} kept:\n"
                   f"lens drop only {n['so_gota']}, no type {n['sem_tipo']},\n"
                   f"combination {n['combinacao']}, veiling only {n['so_nevoa']}")],
        "controle": [("Control (clear weather)",
                      "3 per rain image, with the same\n"
                      f"scene and time of day: {m('controle')} images")],
        "deteccao": [("Preprocessing",
                      "none; PReNet and DeRaindrop, rain\nonly; sharpening, Gaussian and\n"
                      "median, both groups"),
                     ("Seven models",
                      "YOLO11n, EfficientDet-D0 and Faster\nR-CNN, with COCO weights and\n"
                      "fine-tuned on clear weather, plus\nLocateAnything")],
        "analise": [("Per-image measures",
                     "mAP over seven classes; final boxes\n(score from 0.3): recall, precision\n"
                     "and F1, by object size"),
                    ("Comparison",
                     "rain minus control, overall and in\neach stratum, with a 95% interval\n"
                     f"from an image bootstrap\n({milhar(1000, idioma)} resamples)")],
    }


# (x, y, largura, altura) em polegadas, figura de 6,3 x 1,5
CAIXAS = {
    "chuva": (0.01, 0.62, 1.9, 0.87, "chuva"),
    "controle": (0.01, 0.01, 1.9, 0.52, "controle"),
    "deteccao": (2.11, 0.06, 1.98, 1.38, "etapa"),
    "analise": (4.29, 0.06, 2.0, 1.38, "etapa"),
}
LARGURA, ALTURA = 6.3, 1.5
PAD, LINHA, CORPO, TITULO = 0.07, 0.112, 6.5, 7


def seta(eixo, de: tuple, para: tuple) -> None:
    eixo.add_patch(FancyArrowPatch(de, para, arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                   color=TINTA_2, shrinkA=0, shrinkB=0))


def desenhar(idioma: str, n: dict) -> Path:
    tx = textos(idioma, n)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(LARGURA, ALTURA))
    eixo = fig.add_axes((0, 0, 1, 1))
    eixo.set_xlim(0, LARGURA)
    eixo.set_ylim(0, ALTURA)
    eixo.axis("off")
    for chave, (x, y, w, h, fundo) in CAIXAS.items():
        eixo.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                      fc=FUNDO[fundo], ec=BORDA, lw=0.7))
        topo = y + h - PAD
        for i, (titulo, corpo) in enumerate(tx[chave]):
            if i:  # fio entre as secoes do mesmo bloco
                topo -= 0.05
                eixo.plot([x + PAD, x + w - PAD], [topo, topo], color=BORDA, lw=0.4)
                topo -= 0.06
            eixo.text(x + PAD, topo, titulo, ha="left", va="top", fontsize=TITULO,
                      fontweight="bold", color=TINTA)
            topo -= 0.15
            eixo.text(x + PAD, topo, corpo, ha="left", va="top", fontsize=CORPO,
                      color=TINTA, linespacing=1.3)
            topo -= LINHA * (corpo.count("\n") + 1)
    # os dois grupos entram na deteccao; a deteccao entra na analise
    xd, yd, wd, hd, _ = CAIXAS["deteccao"]
    for chave in ("chuva", "controle"):
        x, y, w, h, _ = CAIXAS[chave]
        seta(eixo, (x + w, y + h / 2), (xd, y + h / 2))
    seta(eixo, (xd + wd, yd + hd / 2), (CAIXAS["analise"][0], yd + hd / 2))
    saida = ARTIGO / "figuras" / f"pipeline_{idioma}.pdf"
    saida.parent.mkdir(exist_ok=True)
    fig.savefig(saida)
    fig.savefig(saida.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return saida


# Versao linear: uma etapa por caixa, na ordem da Secao 3, com a subsecao
# embaixo. A versao em blocos acima continua gerada (pipeline_*), para comparar.
# (titulo, corpo, fundo, subsecao)
LINEAR = {
    "pt": [
        ("Chuva", "{total} imagens de\nchuva da\nvalidação do\nBDD100K", "chuva", "Seção 3.2"),
        ("Anotação", "{chuva} ficam, em\nquatro estratos:\nsó gota {so_gota}\nsem tipo {sem_tipo}\n"
         "combinação {combinacao}\nsó névoa {so_nevoa}", "chuva", "Seção 3.3"),
        ("Controle", "tempo claro:\n3 por imagem de\nchuva, com a\nmesma cena e\nperíodo do dia;\n"
         "{controle} imagens", "controle", "Seção 3.3"),
        ("Sete modelos", "três detectores\n(pesos do COCO e\najuste fino) e o\nLocateAnything;\n"
         "alguns com\nderaining ou\nfiltro antes", "etapa", "Seções 3.4 e 3.5"),
        ("Medidas", "por imagem: mAP;\nnas caixas com\nscore ≥ 0,3,\ncobertura,\nprecisão e F1",
         "etapa", "Seção 3.6"),
        ("Comparação", "chuva menos\ncontrole, no\ngrupo e em cada\nestrato, com\nintervalo de 95%\n"
         "(bootstrap)", "chuva", "Seção 3.6"),
    ],
    "en": [
        ("Rain", "{total} rain\nimages from the\nBDD100K\nvalidation split", "chuva", "Section 3.2"),
        ("Annotation", "{chuva} kept, in\nfour strata:\ndrop only {so_gota}\nno type {sem_tipo}\n"
         "combination {combinacao}\nveiling only {so_nevoa}", "chuva", "Section 3.3"),
        ("Control", "clear weather:\n3 per rain image\nwith the same\nscene and time\nof day;\n"
         "{controle} images", "controle", "Section 3.3"),
        ("Seven models", "three detectors\n(COCO weights,\nfine-tuned) and\nLocateAnything;\n"
         "some with\nderaining or a\nfilter first", "etapa", "Sections 3.4 and 3.5"),
        ("Measures", "per image: mAP;\nfor boxes with\nscore ≥ 0.3:\nrecall,\nprecision and F1",
         "etapa", "Section 3.6"),
        ("Comparison", "rain minus\ncontrol, overall\nand per stratum,\nwith a 95%\ninterval\n(bootstrap)",
         "chuva", "Section 3.6"),
    ],
}
L_ALTURA, L_TOPO, L_BASE, L_SETA = 1.25, 1.24, 0.17, 0.17


def desenhar_linear(idioma: str, n: dict) -> Path:
    numeros = {k: milhar(v, idioma) if v >= 1000 else v for k, v in n.items()}
    etapas = LINEAR[idioma]
    largura = (LARGURA - 0.02 - L_SETA * (len(etapas) - 1)) / len(etapas)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(LARGURA, L_ALTURA))
    eixo = fig.add_axes((0, 0, 1, 1))
    eixo.set_xlim(0, LARGURA)
    eixo.set_ylim(0, L_ALTURA)
    eixo.axis("off")
    for i, (titulo, corpo, fundo, secao) in enumerate(etapas):
        x = 0.01 + i * (largura + L_SETA)
        eixo.add_patch(FancyBboxPatch((x, L_BASE), largura, L_TOPO - L_BASE,
                                      boxstyle="round,pad=0,rounding_size=0.05",
                                      fc=FUNDO[fundo], ec=BORDA, lw=0.7))
        eixo.text(x + PAD, L_TOPO - PAD, titulo, ha="left", va="top", fontsize=TITULO,
                  fontweight="bold", color=TINTA)
        eixo.text(x + PAD, L_TOPO - PAD - 0.15, corpo.format(**numeros), ha="left", va="top",
                  fontsize=6, color=TINTA, linespacing=1.3)
        eixo.text(x + largura / 2, 0.07, secao, ha="center", va="center", fontsize=6, color=TINTA_2)
        if i:
            meio = (L_BASE + L_TOPO) / 2
            seta(eixo, (x - L_SETA + 0.02, meio), (x - 0.02, meio))
    saida = ARTIGO / "figuras" / f"pipeline_linear_{idioma}.pdf"
    fig.savefig(saida)
    fig.savefig(saida.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return saida


def main() -> int:
    n = contar()
    for idioma in ("pt", "en"):
        print(desenhar(idioma, n))
        print(desenhar_linear(idioma, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
