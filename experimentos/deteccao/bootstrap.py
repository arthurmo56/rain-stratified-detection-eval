"""Bootstrap do COCOeval: intervalo de confianca sem refazer a avaliacao a cada reamostra.

O evaluate do pycocotools e' o passo caro e e' feito por imagem. Ele roda uma
vez por recorte; cada reamostra so remonta a lista de avaliacoes por imagem e
refaz o accumulate. A reamostragem e' com reposicao dentro de cada celula de
scene e timeofday, as variaveis do pareamento entre chuva e controle.
"""

import copy
import io
from collections import defaultdict
from contextlib import redirect_stdout

import numpy as np
from pycocotools.cocoeval import COCOeval

FREQUENTES = {"person", "car", "truck", "bus", "traffic light"}
AREAS = {"AP_pequeno": 1, "AP_medio": 2, "AP_grande": 3}  # indice no areaRng do pycocotools
MEDIDAS = ["mAP", "mAP_5classes", *AREAS]


def avaliar_imagens(gt, dt, ids: list[int]) -> COCOeval:
    """Roda o evaluate nas imagens dadas. Posicao n de `ids` e' a posicao usada nas reamostras."""
    e = COCOeval(gt, dt, "bbox")
    e.params.imgIds = list(ids)
    with redirect_stdout(io.StringIO()):
        e.evaluate()
    return e


def classes_frequentes(e: COCOeval) -> list[int]:
    return [k for k, c in enumerate(e.params.catIds) if e.cocoGt.cats[c]["name"] in FREQUENTES]


def celulas(imagem: dict, ids: list[int]) -> dict:
    """Posicoes de `ids` agrupadas por (scene, timeofday)."""
    por_celula = defaultdict(list)
    for n, i in enumerate(ids):
        por_celula[(imagem[i]["scene"], imagem[i]["timeofday"])].append(n)
    return {c: np.array(v) for c, v in sorted(por_celula.items())}


def reamostrar(por_celula: dict, rng: np.random.Generator) -> dict:
    return {c: rng.choice(v, size=len(v), replace=True) for c, v in por_celula.items()}


def precisao_remontada(e: COCOeval, posicoes: np.ndarray, so_area_todos: bool = False) -> np.ndarray:
    """Precisao [T,R,K,A] do recorte das imagens em `posicoes`, com repeticao, sem refazer o evaluate.

    O evaluate guarda uma avaliacao por classe, faixa de area e imagem, nesta
    ordem. Montar a lista do recorte e rodar o accumulate sobre ela da' o mesmo
    numero que avaliar o recorte do zero, desde que as imagens estejam na
    ordem do id, como o evaluate as ordena: o accumulate desempata scores
    iguais pela ordem das imagens, e o Faster R-CNN tem muitos empates (no
    3 para 1, a ordem por celula mudava o AP em ate 7e-5).

    O pycocotools preenche a precisao de uma classe e faixa em todos os
    limiares de IoU e de revocacao, ou em nenhum (-1, sem verdade).

    Com `so_area_todos`, so a primeira faixa de area (todos os tamanhos) e'
    remontada, e A = 1: o mesmo numero para essa faixa, em um quarto do tempo.
    """
    posicoes = np.sort(posicoes)
    n_img, n_area = len(e._paramsEval.imgIds), len(e._paramsEval.areaRng)
    sub = copy.copy(e)
    faixas = range(1) if so_area_todos else range(n_area)
    sub.evalImgs = [e.evalImgs[k * n_area * n_img + a * n_img + i]
                    for k in range(len(e._paramsEval.catIds)) for a in faixas for i in posicoes]
    sub.params = copy.deepcopy(e.params)
    if so_area_todos:
        sub.params.areaRng, sub.params.areaRngLbl = e.params.areaRng[:1], e.params.areaRngLbl[:1]
    sub.params.imgIds = list(range(len(posicoes)))
    sub.params.maxDets = [e.params.maxDets[-1]]  # o AP do COCO usa so o maior
    sub._paramsEval = copy.deepcopy(sub.params)
    with redirect_stdout(io.StringIO()):
        sub.accumulate()
    p = sub.eval["precision"][..., 0]  # [T,R,K,A]
    com_verdade = (p > -1).all(axis=(0, 1))
    if not np.array_equal(com_verdade, (p > -1).any(axis=(0, 1))):
        raise SystemExit("precisao preenchida so em parte dos limiares: o mAP daqui nao seria o do pycocotools")
    return p


def ap_por_classe(e: COCOeval, posicoes: np.ndarray, so_iou50: bool = False) -> np.ndarray:
    """AP de cada classe e faixa de area [K, A] no recorte das imagens em `posicoes`, com repeticao.

    NaN onde o recorte nao tem verdade da classe naquela faixa. Por isso a
    media das classes daqui e' o mAP do summarize. Com `so_iou50`, o AP e' o do
    limiar de IoU 0,5 (AP50), pela mesma remontagem.
    """
    p = precisao_remontada(e, posicoes)
    com_verdade = (p > -1).all(axis=(0, 1))
    if so_iou50:
        p = p[:1]
    return np.where(com_verdade, p.mean(axis=(0, 1)), np.nan)


def media(x: np.ndarray) -> float:
    return float(np.mean(x[~np.isnan(x)])) if (~np.isnan(x)).any() else np.nan


def aplicar_referencia(ap: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    """AP [K,A] com as classes da referencia: a que a referencia deixa de fora sai, a que some do sorteio volta com o AP dela."""
    return np.where(np.isnan(referencia), np.nan, np.where(np.isnan(ap), referencia, ap))


def medidas(e: COCOeval, posicoes: np.ndarray, k5: list[int], referencia: np.ndarray | None = None) -> dict:
    """mAP, mAP das cinco classes e AP por tamanho do recorte das imagens em `posicoes`.

    Sem `referencia`, a media e' sobre as classes com verdade no recorte, como
    no pycocotools (a conferencia contra o metrics.json). Com a `referencia`
    (ap_por_classe da amostra original, depois de classes_comuns), as classes
    da media sao as dela: a classe NaN na referencia fica fora, e a
    classe que some de uma reamostra entra com o AP dela na amostra original.
    Sem isso, quando o sorteio deixa de fora a unica imagem com trem, o mAP
    vira a media de 7 classes e sobe, e o intervalo sai largo para cima.
    """
    ap = ap_por_classe(e, posicoes)
    if referencia is not None:
        ap = aplicar_referencia(ap, referencia)
    return {"mAP": media(ap[:, 0]), "mAP_5classes": media(ap[k5, 0]),
            **{nome: media(ap[:, a]) for nome, a in AREAS.items()}}


def classes_comuns(*originais: np.ndarray) -> list[np.ndarray]:
    """As referencias dos lados de uma comparacao, so com as classes que todos os lados tem.

    Recebe o ap_por_classe da amostra original de cada lado (no estrato, o
    lado do controle e' o controle inteiro, de onde saem os sorteios). Classe
    sem verdade num lado vira NaN em todos, e o mAP dos dois lados sai da
    mesma lista de classes. Sem isso, um controle sem imagem com trem (o do
    pareado_3para1_sem_descarte, por exemplo) faria a media de 7 classes
    contra 8 da chuva, com o trem de AP 0, e a diferenca cairia 3,6 pontos no
    YOLO11n do fine-tune sem nada a ver com a chuva.
    """
    fora = np.logical_or.reduce([np.isnan(o) for o in originais])
    return [np.where(fora, np.nan, o) for o in originais]


def classes_fora(e: COCOeval, *originais: np.ndarray) -> str:
    """Classes com verdade em algum lado e fora da comparacao, no mAP de todas as areas."""
    k_fora = [k for k in range(len(e.params.catIds))
              if any(not np.isnan(o[k, 0]) for o in originais) and any(np.isnan(o[k, 0]) for o in originais)]
    return " ".join(e.cocoGt.cats[e.params.catIds[k]]["name"] for k in k_fora)


def ic95(x) -> tuple[float, float]:
    inf, sup = np.nanpercentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return float(inf), float(sup)


def p_bootstrap(x) -> float:
    """p bicaudal do bootstrap: 2 x min(fracao das reamostras <= 0, fracao >= 0), no maximo 1.

    Reamostras sem valor (NaN) ficam de fora. Com B reamostras o menor p que
    nao e' zero e' 2/B; zero quer dizer que todas ficaram do mesmo lado.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(x <= 0), np.mean(x >= 0))))
