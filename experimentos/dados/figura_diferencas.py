"""Figura 3 do artigo: chuva menos controle, com intervalo de 95%, nos sete modelos.

Dois paineis, cobertura e precisao, nas caixas finais (detectores com score a
partir de 0,3, LocateAnything com toda caixa). Em cada modelo, um ponto
para os objetos pequenos e um para os medios e grandes. Ponto cheio: o
intervalo nao contem o zero; ponto vazado: contem. Os numeros saem das tabelas
`precisao_chuva_controle.csv` do conjunto sem as descartadas, sem
pre-processamento, no grupo inteiro.

Gera uma versao em portugues e outra em ingles (main.tex), em artigo/figuras/.

    python experimentos/dados/figura_diferencas.py
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ARTIGO, TABELAS  # noqa: E402

T = TABELAS / "pareado_3para1_sem_descarte"
# (pasta, detector na tabela, chave do rotulo), de cima para baixo na figura
MODELOS = [
    (T, "yolo11n", "yolo_coco"),
    (T, "efficientdet", "effdet_coco"),
    (T, "fasterrcnn", "faster_coco"),
    (T / "20261107-2321-yolo11n-treino_claro", "yolo11n", "yolo_ft"),
    (T / "20261123-2122-efficientdet-treino_claro-v2", "efficientdet", "effdet_ft"),  # retreino
    (T / "20261114-2341-fasterrcnn-treino_claro", "fasterrcnn", "faster_ft"),
    (T / "locateanything", "locateanything", "locate"),
]
TEXTO = {
    "pt": {
        "yolo_coco": "YOLO11n (COCO)", "effdet_coco": "EfficientDet-D0 (COCO)",
        "faster_coco": "Faster R-CNN (COCO)", "yolo_ft": "YOLO11n (ajuste fino)",
        "effdet_ft": "EfficientDet-D0 (ajuste fino)", "faster_ft": "Faster R-CNN (ajuste fino)",
        "locate": "LocateAnything",
        "cobertura": "Cobertura", "precisao": "Precisão",
        "pequeno": "Pequenos", "medio_grande": "Médios e grandes",
        "eixo": "Chuva menos controle (pontos percentuais)",
        "vazado": "vazado: o intervalo contém o zero",
    },
    "en": {
        "yolo_coco": "YOLO11n (COCO)", "effdet_coco": "EfficientDet-D0 (COCO)",
        "faster_coco": "Faster R-CNN (COCO)", "yolo_ft": "YOLO11n (fine-tuned)",
        "effdet_ft": "EfficientDet-D0 (fine-tuned)", "faster_ft": "Faster R-CNN (fine-tuned)",
        "locate": "LocateAnything",
        "cobertura": "Recall", "precisao": "Precision",
        "pequeno": "Small", "medio_grande": "Medium and large",
        "eixo": "Rain minus control (percentage points)",
        "vazado": "hollow: the interval contains zero",
    },
}
# Paleta categorica de referencia (slots 1 e 2), validada no fundo claro.
COR = {"pequeno": "#2a78d6", "medio_grande": "#eb6834"}
MARCA = {"pequeno": "o", "medio_grande": "s"}
DESLOCA = {"pequeno": -0.17, "medio_grande": 0.17}
TINTA, TINTA_2, GRADE = "#0b0b0b", "#52514e", "#d9d8d4"


def ler(pasta: Path, detector: str) -> dict:
    """{(medida, faixa): (diferenca, inf, sup)} em pontos percentuais."""
    with open(pasta / "precisao_chuva_controle.csv", encoding="utf-8") as f:
        linhas = [r for r in csv.DictReader(f)
                  if r["detector"] == detector and r["preprocessamento"] == "nenhum" and r["recorte"] == "grupo"]
    return {(r["medida"], r["faixa"]): tuple(100 * float(r[c]) for c in
                                            ("diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup"))
            for r in linhas}


def desenhar(idioma: str, dados: list[dict]) -> Path:
    tx = TEXTO[idioma]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": TINTA_2,
                         "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA})
    fig, eixos = plt.subplots(1, 2, figsize=(6.3, 3.1), sharey=True)
    n = len(MODELOS)
    for eixo, medida in zip(eixos, ("cobertura", "precisao")):
        eixo.axvline(0, color=TINTA_2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for corte in (0.5, 3.5):  # separa COCO, ajuste fino e LocateAnything
            eixo.axhline(corte, color=GRADE, lw=0.8, zorder=0)
        for i, d in enumerate(dados):
            y = n - 1 - i
            for faixa in ("pequeno", "medio_grande"):
                v, inf, sup = d[(medida, faixa)]
                fora = inf > 0 or sup < 0
                yy = y + DESLOCA[faixa]
                eixo.plot([inf, sup], [yy, yy], color=COR[faixa], lw=1.6, solid_capstyle="round", zorder=2)
                eixo.plot(v, yy, marker=MARCA[faixa], ms=5, mew=1.4, color=COR[faixa],
                          mfc=COR[faixa] if fora else "white", zorder=3)
        eixo.set_title(tx[medida], color=TINTA, fontsize=9)
        eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
        eixo.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:.0f}".replace("-", "−")))
        eixo.grid(axis="x", color=GRADE, lw=0.5)
        eixo.set_axisbelow(True)
        for lado in ("top", "right"):
            eixo.spines[lado].set_visible(False)
    eixos[0].set_yticks(range(n))
    eixos[0].set_yticklabels([tx[c] for _, _, c in MODELOS][::-1])
    eixos[0].set_ylim(-0.6, n - 0.4)
    alcas = [plt.Line2D([], [], color=COR[f], marker=MARCA[f], ms=5, lw=1.6, label=tx[f])
             for f in ("pequeno", "medio_grande")]
    alcas.append(plt.Line2D([], [], color=TINTA_2, marker="o", mfc="white", ms=5, lw=0, label=tx["vazado"]))
    fig.legend(handles=alcas, loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.55, 1.0))
    fig.supxlabel(tx["eixo"], fontsize=7.5, x=0.6, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    saida = ARTIGO / "figuras" / f"diferencas_{idioma}.pdf"
    saida.parent.mkdir(exist_ok=True)
    fig.savefig(saida)
    fig.savefig(saida.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return saida


def main() -> int:
    dados = [ler(p, det) for p, det, _ in MODELOS]
    for d, (_, det, chave) in zip(dados, MODELOS):
        faltam = {(m, f) for m in ("cobertura", "precisao") for f in ("pequeno", "medio_grande")} - set(d)
        if faltam:
            raise SystemExit(f"{chave}: faltam {sorted(faltam)}")
    for idioma in TEXTO:
        print(desenhar(idioma, dados))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
