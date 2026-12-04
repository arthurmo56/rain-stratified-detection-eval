"""Retreino do EfficientDet-D0 no tempo claro do train do BDD100K, com duas mudancas em relacao ao treinar_finetune.py.

O codigo e' o do treinar_finetune.py, que gerou o treino de 14/11 (20261114-2341-efficientdet-treino_claro),
com SO duas mudancas, ambas da receita oficial do EfficientDet (effdet 0.4.1, transforms_coco_train e train.py):

1. variacao de escala de 0,1 a 2,0 no aumento: no treino, o ResizePad vira o RandomResizePad do effdet
   (scale=(0,1; 2,0), interpolacao aleatoria entre bilinear e bicubico, como em transforms_coco_train),
   depois do espelhamento. A validacao segue com o ResizePad bicubico do treinar_finetune.py;
2. media movel dos pesos com decaimento 0,9998 (timm ModelEmaV2, atualizada a cada passo do otimizador,
   como no train.py oficial do effdet). A validacao e o best.pt usam os pesos da media movel.

O resto e' o mesmo: 50 epocas, entrada 512, lote 32, taxa 0,04, aquecimento de uma epoca, cosseno,
decaimento 4e-5, corte de gradiente 10, semente 42, precisao mista, o mesmo pacote (bdd_claro_yolo.zip),
os mesmos pesos COCO conferidos pelo sha256 e a mesma inicializacao da cabeca (incluindo a do RetinaNet
para rider e traffic sign). O docstring do treinar_finetune.py descreve essas partes. So o
EfficientDet-D0 roda aqui (--detector efficientdet); o codigo do Faster R-CNN continua no arquivo,
sem uso.

Roda no Colab, chamado pelo notebook treino_efficientdet_v2.ipynb, que sobe junto com ele para a pasta
tcc_finetune do Google Drive. O last.pt (modelo, media movel, otimizador) e' gravado no fim de cada
epoca na pasta de saida, e --retomar continua dele depois de uma queda da sessao.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import psutil
import torch
from PIL import Image

SEED = 42
TREINO_BASE = "20261114-2341-efficientdet-treino_claro"  # o treino de 14/11, que este substitui se o mAP de validacao passar de 0,1423
# Os mesmos nomes do data_treino.yaml do YOLO11n: motor e bike escritos como no COCO, para casar.
NOMES_COCO_NO_TREINO = {"motor": "motorcycle", "bike": "bicycle"}

RECEITAS = {
    "fasterrcnn": {
        "epocas": 12, "lote": 8, "taxa_base": 0.02, "lote_base": 16, "momento": 0.9, "decaimento": 1e-4,
        "aquecimento_iter": 1000, "aquecimento_fator": 0.001, "agenda": "degraus", "degraus": (2 / 3, 11 / 12),
        "corte_gradiente": None,
        "pesos_sha256": "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384",
    },
    "efficientdet": {
        "epocas": 50, "lote": 32, "taxa_base": 0.08, "lote_base": 64, "momento": 0.9, "decaimento": 4e-5,
        "aquecimento_iter": None, "aquecimento_fator": 0.1, "agenda": "cosseno", "degraus": None,
        "corte_gradiente": 10.0,
        "escala": (0.1, 2.0), "media_movel": 0.9998,  # as duas mudancas deste retreino
        "pesos_sha256": "f153e0cfe3c987981ab2d02ce32c8a5fa0b4092bc97abcf95c887e2e05bd4003",
    },
}


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def conferir_pesos(url: str, esperado: str) -> str:
    """Os pesos baixados pela biblioteca tem que ser os mesmos das runs COCO."""
    arquivo = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name
    assert sha256(arquivo) == esperado, f"{arquivo.name} difere dos pesos das runs COCO"
    return arquivo.name


def ids_coco() -> dict[str, int]:
    """Nome -> id do COCO (1 a 90), pela lista que acompanha os pesos do torchvision."""
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

    nomes = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]  # indice = id do COCO
    return {n: i for i, n in enumerate(nomes) if n not in ("__background__", "N/A")}


def ler_rotulos(arquivo: Path, largura: int, altura: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotulo do YOLO (classe, centro e tamanho de 0 a 1) -> classe e caixa x1, y1, x2, y2 em pixels."""
    linhas = [l.split() for l in arquivo.read_text(encoding="utf-8").splitlines() if l.strip()]
    v = np.array(linhas, dtype=np.float64).reshape(-1, 5)
    cx, cy, w, h = v[:, 1] * largura, v[:, 2] * altura, v[:, 3] * largura, v[:, 4] * altura
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
    manter = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    return v[manter, 0].astype(np.int64), xyxy[manter]


# ---------------------------------------------------------------------------------------------
# Preparo de cada imagem. Fica separado do modelo, porque roda nos processos de carga.


class PreparoFasterRCNN:
    """Imagem em uint8 no tamanho original: o proprio modelo redimensiona (GeneralizedRCNNTransform)."""

    def __call__(self, img: Image.Image, cls: np.ndarray, xyxy: np.ndarray, espelhar: bool):
        x = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1)
        caixas = torch.from_numpy(xyxy)
        if espelhar:
            x = x.flip(-1)
            largura = x.shape[-1]
            caixas = torch.stack([largura - caixas[:, 2], caixas[:, 1], largura - caixas[:, 0], caixas[:, 3]], 1)
        return x, {"boxes": caixas, "labels": torch.from_numpy(cls) + 1}

    @staticmethod
    def juntar(lote):
        return [x for x, _ in lote], [a for _, a in lote]


class PreparoEfficientDet:
    """O mesmo ResizePad da inferencia (detectores.py): reduz mantendo a proporcao e preenche com a media.

    O espelhamento vem antes, na imagem original, para a imagem ficar sempre no canto superior
    esquerdo, como na inferencia. O effdet quer a caixa em y1, x1, y2, x2 e a classe a partir de 1.
    """

    def __init__(self, cfg: dict, escala: tuple | None = None):
        from effdet.data.transforms import ImageToNumpy, RandomFlip, RandomResizePad, ResizePad, resolve_fill_color

        cor = resolve_fill_color(cfg["fill_color"], cfg["mean"])
        if escala:  # no treino: RandomResizePad, como transforms_coco_train do effdet
            self.redimensionar = RandomResizePad(target_size=cfg["input_size"][-2:], scale=escala,
                                                 interpolation="random", fill_color=cor)
        else:
            self.redimensionar = ResizePad(target_size=cfg["input_size"][-2:], interpolation=cfg["interpolation"],
                                           fill_color=cor)
        self.espelho = RandomFlip(horizontal=True, prob=1.0)
        self.para_numpy = ImageToNumpy()

    def __call__(self, img: Image.Image, cls: np.ndarray, xyxy: np.ndarray, espelhar: bool):
        tamanho = img.size
        anno = {"bbox": xyxy[:, [1, 0, 3, 2]].copy(), "cls": (cls + 1).astype(np.float32)}
        if espelhar:
            img, anno = self.espelho(img, anno)
        img, anno = self.redimensionar(img, anno)
        x, anno = self.para_numpy(img, anno)
        anno["img_size"] = tamanho
        return torch.from_numpy(x), anno

    @staticmethod
    def juntar(lote):
        n = max(len(a["cls"]) for _, a in lote)
        bbox = torch.full((len(lote), n, 4), -1.0)
        cls = torch.full((len(lote), n), -1.0)
        for i, (_, a) in enumerate(lote):
            bbox[i, :len(a["cls"])] = torch.from_numpy(a["bbox"])
            cls[i, :len(a["cls"])] = torch.from_numpy(a["cls"])
        alvo = {"bbox": bbox, "cls": cls,
                "img_scale": torch.tensor([a["img_scale"] for _, a in lote], dtype=torch.float32),
                "img_size": torch.tensor([a["img_size"] for _, a in lote], dtype=torch.float32)}
        return torch.stack([x for x, _ in lote]), alvo


class Pacote(torch.utils.data.Dataset):
    def __init__(self, raiz: Path, parte: str, preparo, espelhar: bool, limite: int | None = None):
        self.imagens = sorted((raiz / "images" / parte).glob("*.jpg"))[:limite]
        self.rotulos = raiz / "labels" / parte
        self.preparo, self.espelhar = preparo, espelhar
        assert self.imagens, f"nenhuma imagem em {raiz / 'images' / parte}"

    def __len__(self):
        return len(self.imagens)

    def caixas(self, i: int):
        with Image.open(self.imagens[i]) as img:
            largura, altura = img.size
        return (largura, altura), *ler_rotulos(self.rotulos / f"{self.imagens[i].stem}.txt", largura, altura)

    def __getitem__(self, i: int):
        img = Image.open(self.imagens[i]).convert("RGB")
        cls, xyxy = ler_rotulos(self.rotulos / f"{self.imagens[i].stem}.txt", *img.size)
        espelhar = self.espelhar and torch.rand(()).item() < 0.5
        return self.preparo(img, cls, xyxy, espelhar)


# ---------------------------------------------------------------------------------------------
# Detectores


class FasterRCNN:
    def __init__(self, classes: list[str], receita: dict):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        pesos = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        self.modelo = fasterrcnn_resnet50_fpn(weights=pesos)  # configuracao padrao, como nas runs
        self.arquivo_pesos = conferir_pesos(pesos.url, receita["pesos_sha256"])
        ids = ids_coco()
        velho = self.modelo.roi_heads.box_predictor
        novo = FastRCNNPredictor(velho.cls_score.in_features, len(classes) + 1)
        origem = {0: 0} | {j: ids[n] for j, n in enumerate(classes, start=1) if n in ids}  # 0 e' o fundo
        with torch.no_grad():
            # rider e traffic sign comecam como no Faster R-CNN original (Detectron): peso com desvio
            # 0,01 na classe e 0,001 na caixa, vies zero
            novo.cls_score.weight.normal_(0, 0.01)
            novo.bbox_pred.weight.normal_(0, 0.001)
            novo.cls_score.bias.zero_()
            novo.bbox_pred.bias.zero_()
            for j, i in origem.items():
                novo.cls_score.weight[j] = velho.cls_score.weight[i]
                novo.cls_score.bias[j] = velho.cls_score.bias[i]
                novo.bbox_pred.weight[4 * j:4 * j + 4] = velho.bbox_pred.weight[4 * i:4 * i + 4]
                novo.bbox_pred.bias[4 * j:4 * j + 4] = velho.bbox_pred.bias[4 * i:4 * i + 4]
        self.modelo.roi_heads.box_predictor = novo
        self.do_coco = [classes[j - 1] for j in origem if j]
        t = self.modelo.transform
        self.entrada = f"lado menor {t.min_size[0]}, lado maior ate {t.max_size} (GeneralizedRCNNTransform)"
        self.preparo = PreparoFasterRCNN()

    def rede(self):
        return self.modelo

    def perdas(self, x, alvos, dispositivo):
        x = [i.to(dispositivo, non_blocking=True).float().div_(255) for i in x]
        alvos = [{"boxes": a["boxes"].to(dispositivo), "labels": a["labels"].to(dispositivo)} for a in alvos]
        perdas = self.modelo(x, alvos)
        return sum(perdas.values()), perdas

    @torch.no_grad()
    def detectar(self, x, alvos, dispositivo):
        saida = self.modelo([i.to(dispositivo, non_blocking=True).float().div_(255) for i in x])
        return [(s["boxes"].cpu(), s["scores"].cpu(), s["labels"].cpu()) for s in saida]


class EfficientDetD0:
    def __init__(self, classes: list[str], receita: dict):
        from effdet import DetBenchTrain, create_model
        from effdet.data import resolve_input_config

        coco = create_model("tf_efficientdet_d0", pretrained=True)
        self.arquivo_pesos = conferir_pesos(coco.config.url, receita["pesos_sha256"])
        # Com num_classes diferente de 90, o effdet carrega os pesos COCO e troca a torre de
        # classificacao inteira por uma nova. Aqui a torre volta a ser a do COCO, e so a ultima
        # camada fica com 10 classes, com as linhas das 8 que casam copiadas do COCO.
        # As duas novas comecam como a ultima camada do RetinaNet (Lin et al., 2017): peso com
        # desvio 0,01 e vies de probabilidade a priori 0,01. A inicializacao do effdet supoe a torre
        # nova; com a torre do COCO ela da logit perto de 8 em toda ancora, e rider e traffic
        # sign disparam em todo lugar.
        modelo = create_model("tf_efficientdet_d0", pretrained=True, num_classes=len(classes))
        assert coco.config.num_classes == 90
        ids = ids_coco()
        origem = {j: ids[n] - 1 for j, n in enumerate(classes) if n in ids}  # o effdet numera de 0 a 89
        ancoras = len(modelo.config.aspect_ratios) * modelo.config.num_scales
        a_priori = -math.log((1 - 0.01) / 0.01)
        velho, novo = coco.state_dict(), modelo.state_dict()
        with torch.no_grad():
            for k in novo:
                if k.startswith("class_net.predict.conv_pw."):
                    v = velho[k].view(ancoras, 90, *velho[k].shape[1:])
                    n = novo[k].view(ancoras, len(classes), *novo[k].shape[1:])
                    for j in range(len(classes)):
                        if j in origem:
                            n[:, j] = v[:, origem[j]]
                        elif k.endswith(".weight"):
                            n[:, j].normal_(0, 0.01)
                        else:
                            n[:, j] = a_priori
                else:
                    assert novo[k].shape == velho[k].shape, k
                    novo[k] = velho[k]
        modelo.load_state_dict(novo)
        self.bench = DetBenchTrain(modelo, create_labeler=True)
        self.do_coco = [classes[j] for j in origem]
        cfg = resolve_input_config({}, model_config=modelo.config)
        self.media = torch.tensor([v * 255 for v in cfg["mean"]]).view(1, 3, 1, 1)
        self.desvio = torch.tensor([v * 255 for v in cfg["std"]]).view(1, 3, 1, 1)
        self.entrada = (f"{cfg['input_size'][-1]}x{cfg['input_size'][-2]}, ResizePad do effdet ({cfg['interpolation']}), "
                        f"preenchimento com a media")
        self.preparo = PreparoEfficientDet(cfg)
        self.preparo_treino = PreparoEfficientDet(cfg, escala=receita["escala"])
        self.bench_media = None

    def rede(self):
        return self.bench.model

    def usar_media_movel(self, media):
        """Validacao e best.pt passam a usar os pesos da media movel (timm ModelEmaV2)."""
        from effdet import DetBenchTrain

        self.media_movel = media
        self.bench_media = DetBenchTrain(media.module, create_labeler=True)

    def _entrada(self, x, alvo, dispositivo):
        x = (x.to(dispositivo, non_blocking=True).float() - self.media.to(dispositivo)) / self.desvio.to(dispositivo)
        return x, {k: v.to(dispositivo, non_blocking=True) for k, v in alvo.items()}

    def perdas(self, x, alvo, dispositivo):
        saida = self.bench(*self._entrada(x, alvo, dispositivo))
        # a perda total do effdet pesa a da caixa por 50; nao e' a soma simples das duas
        return saida["loss"], {"class_loss": saida["class_loss"], "box_loss": saida["box_loss"]}

    @torch.no_grad()
    def detectar(self, x, alvo, dispositivo):
        bench = self.bench_media if self.bench_media is not None else self.bench
        det = bench(*self._entrada(x, alvo, dispositivo))["detections"].cpu()  # x1, y1, x2, y2, score, classe
        saida = []
        for d in det:
            d = d[d[:, 4] > 0]  # linhas zeradas sao preenchimento ate 100
            saida.append((d[:, :4], d[:, 4], d[:, 5].long()))
        return saida


DETECTORES = {"fasterrcnn": FasterRCNN, "efficientdet": EfficientDetD0}


# ---------------------------------------------------------------------------------------------
# Treino


def fator_taxa(r: dict, passo: int, epoca: int, n_iter: int, epocas: int) -> float:
    if r["agenda"] == "degraus":
        fator = 0.1 ** sum(epoca >= round(f * epocas) for f in r["degraus"])
    else:
        fator = 0.5 * (1 + math.cos(math.pi * passo / (epocas * n_iter)))
    aquecimento = r["aquecimento_iter"] or n_iter
    if passo < aquecimento:
        fator *= r["aquecimento_fator"] + (1 - r["aquecimento_fator"]) * passo / aquecimento
    return fator


def verdade_coco(validacao: Pacote, classes: list[str]) -> dict:
    imagens, anotacoes = [], []
    for i in range(len(validacao)):
        (largura, altura), cls, xyxy = validacao.caixas(i)
        imagens.append({"id": i, "width": largura, "height": altura})
        for c, (x1, y1, x2, y2) in zip(cls.tolist(), xyxy.tolist()):
            anotacoes.append({"id": len(anotacoes) + 1, "image_id": i, "category_id": c + 1,
                              "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    return {"images": imagens, "annotations": anotacoes,
            "categories": [{"id": k + 1, "name": n} for k, n in enumerate(classes)]}


def validar(det, carregador, gt, dispositivo) -> dict:
    """mAP da validacao do treino nas 10 classes, com o pycocotools, em precisao cheia."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    det.rede().eval()
    if hasattr(det, "bench"):
        det.bench.eval()
    if getattr(det, "bench_media", None) is not None:
        det.bench_media.eval()
    resultados, i = [], 0
    for x, alvo in carregador:
        for caixas, scores, rotulos in det.detectar(x, alvo, dispositivo):
            for (x1, y1, x2, y2), s, c in zip(caixas.tolist(), scores.tolist(), rotulos.tolist()):
                resultados.append({"image_id": i, "category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1],
                                   "score": float(s)})
            i += 1
    if not resultados:
        return {"mAP": 0.0, "mAP_50": 0.0, "caixas": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        avaliacao = COCOeval(coco_gt, coco_gt.loadRes(resultados), "bbox")
        avaliacao.evaluate()
        avaliacao.accumulate()
        avaliacao.summarize()
    return {"mAP": round(float(avaliacao.stats[0]), 4), "mAP_50": round(float(avaliacao.stats[1]), 4),
            "caixas": len(resultados)}


class Monitor:
    """Uso da GPU e da CPU a cada 5 s, para mostrar qual das duas segura o treino (como no YOLO11n)."""

    def __init__(self, ativo: bool):
        self.amostras, self.fim, self.inicio = [], threading.Event(), time.time()
        if ativo:
            psutil.cpu_percent()
            threading.Thread(target=self._rodar, daemon=True).start()

    def _rodar(self):
        while not self.fim.wait(5):
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            self.amostras.append({"s": round(time.time() - self.inicio), "gpu_pct": int(gpu[0]) if gpu else None,
                                  "cpu_pct": psutil.cpu_percent()})

    def resumo(self, chave: str):
        v = sorted(u[chave] for u in self.amostras if u["s"] > 60 and u[chave] is not None)
        return {"media": round(sum(v) / len(v), 1), "mediana": v[len(v) // 2], "amostras": len(v)} if v else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--detector", required=True, choices=["efficientdet"])
    p.add_argument("--dados", required=True, type=Path, help="pasta extraida do bdd_claro_yolo.zip")
    p.add_argument("--pacote", required=True, type=Path, help="bdd_claro_yolo.json")
    p.add_argument("--saida", required=True, type=Path, help="pasta treinos/ no Drive")
    p.add_argument("--epocas", type=int, help="total planejado; sem ele, o da receita")
    p.add_argument("--parar-apos", type=int, help="para depois de N epocas, para medir o custo")
    p.add_argument("--retomar", help="treino_id a retomar do last.pt")
    p.add_argument("--lote", type=int, help="sem ele, o da receita; a taxa acompanha o lote")
    p.add_argument("--limite", type=int, help="so para o smoke: N imagens de cada parte")
    args = p.parse_args()

    r = RECEITAS[args.detector]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = dispositivo == "cuda"
    pacote = json.loads(args.pacote.read_text(encoding="utf-8"))
    classes = [NOMES_COCO_NO_TREINO.get(n, n) for n in pacote["classes"]]

    estado = None
    if args.retomar:
        pasta = args.saida / args.retomar
        estado = torch.load(pasta / "weights" / "last.pt", map_location="cpu", weights_only=False)
        config = estado["config"]
        # A checagem das 2 primeiras epocas vira o comeco do treino completo: ao retomar, vale o
        # --parar-apos desta chamada, e sem ele o treino segue ate as epocas planejadas.
        config["parar_apos"] = args.parar_apos
        print(f"Retomando {args.retomar} depois da época {estado['epoca']}")
    else:
        agora = datetime.now(ZoneInfo("America/Sao_Paulo"))
        config = {
            "treino_id": agora.strftime("%Y%m%d-%H%M") + f"-{args.detector}-treino_claro-v2"
                         + ("-smoke" if args.limite else ""),
            "data": agora.isoformat(timespec="seconds"),
            "epocas": args.epocas or r["epocas"],
            "parar_apos": args.parar_apos,
            "lote": args.lote or r["lote"],
            "limite": args.limite,
        }
        pasta = args.saida / config["treino_id"]
        (pasta / "weights").mkdir(parents=True, exist_ok=False)
    epocas, lote = config["epocas"], config["lote"]
    taxa = r["taxa_base"] * lote / r["lote_base"]

    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    det = DETECTORES[args.detector](classes, r)
    rede = det.rede().to(dispositivo)
    if hasattr(det, "bench"):
        det.bench.to(dispositivo)
    from timm.utils import ModelEmaV2

    media = ModelEmaV2(rede, decay=r["media_movel"])  # copia dos pesos de partida; atualizada a cada passo
    det.usar_media_movel(media)
    det.bench_media.to(dispositivo)  # o bench novo cria as ancoras na CPU; sem isto a validacao falha na GPU
    parametros = [q for q in rede.parameters() if q.requires_grad]
    otimizador = torch.optim.SGD(parametros, lr=taxa, momentum=r["momento"], weight_decay=r["decaimento"])
    escala = torch.amp.GradScaler("cuda", enabled=gpu)

    treino = Pacote(args.dados, "treino", det.preparo_treino, espelhar=True, limite=config["limite"])
    validacao = Pacote(args.dados, "validacao", det.preparo, espelhar=False, limite=config["limite"])
    gt = verdade_coco(validacao, classes)
    trabalhadores = min(os.cpu_count() or 1, 12) if gpu else 0
    carga = {"num_workers": trabalhadores, "pin_memory": gpu, "collate_fn": det.preparo.juntar}
    n_iter = len(treino) // lote
    assert n_iter > 0, "lote maior que o conjunto"

    inicio_epoca, passo, melhor, historico, duracao = 0, 0, {"epoca": None, "mAP": -1.0}, [], 0.0
    if estado:
        rede.load_state_dict(estado["modelo"])
        media.module.load_state_dict(estado["media_movel"])
        otimizador.load_state_dict(estado["otimizador"])
        escala.load_state_dict(estado["escala"])
        inicio_epoca, passo, melhor = estado["epoca"], estado["passo"], estado["melhor"]
        historico, duracao = estado["historico"], estado["duracao_s"]

    print(f"{config['treino_id']} | {args.detector} | {len(treino)} imagens de treino, {len(validacao)} de validação | "
          f"lote {lote}, {n_iter} iterações por época, {epocas} épocas | taxa {taxa:g} | {dispositivo}"
          + (f" ({torch.cuda.get_device_name(0)}, {os.cpu_count()} CPUs)" if gpu else ""), flush=True)
    print(f"classes que partem do COCO: {', '.join(det.do_coco)}", flush=True)

    monitor = Monitor(ativo=gpu)
    inicio_sessao = time.time()

    def escrever_manifest():
        with open(pasta / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(historico[0]))
            w.writeheader()
            w.writerows(historico)
        with open(pasta / "uso_maquina.csv", "w", encoding="utf-8") as f:
            f.write("s,gpu_pct,cpu_pct\n")
            f.writelines(f"{u['s']},{u['gpu_pct']},{u['cpu_pct']}\n" for u in monitor.amostras)
        melhor_pt = pasta / "weights" / "best.pt"
        manifest = {
            "treino_id": config["treino_id"],
            "data": config["data"],
            "detector": args.detector,
            "checkpoint_inicial": det.arquivo_pesos,
            "checkpoint_inicial_sha256": r["pesos_sha256"],
            "script_base": "treinar_finetune.py, sha256 c5da1c92eeba36895b2cae8bbb1cd55ff8033b855e5cc4754b252cc51a203f09",
            "checkpoint_treino": "BDD100K",
            "conjunto": pacote["conjunto"],
            "conjunto_sha256": pacote["lista_sha256"],
            "pacote_sha256": pacote["pacote"]["sha256"],
            "commit_pacote": pacote["commit_codigo"],
            "script_sha256": sha256(Path(__file__)),
            "classes": pacote["classes"],
            "nomes_no_treino": classes,
            "classes_iniciadas_do_coco": det.do_coco,
            "entrada": det.entrada,
            "epocas_planejadas": epocas,
            "parar_apos": config["parar_apos"],
            "epocas_feitas": len(historico),
            "tempo_por_epoca_s": [{"epoca": h["epoca"], "segundos": h["segundos_treino"]} for h in historico],
            "lote": lote,
            "receita": {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items() if k != "pesos_sha256"},
            "taxa": taxa,
            "aumento": "espelhamento horizontal com p=0,5, depois RandomResizePad do effdet com escala de 0,1 a 2,0 "
                       "e interpolacao aleatoria (bilinear ou bicubico); validacao com ResizePad bicubico",
            "mudancas_v2": {
                "treino_base": TREINO_BASE,
                "variacao_de_escala": list(r["escala"]),
                "media_movel_decaimento": r["media_movel"],
                "media_movel": "timm ModelEmaV2, atualizada a cada passo do otimizador; validacao e best.pt usam a media movel",
                "o_resto": "identico ao treino de 14/11 (script c5da1c92...): 50 epocas, 512, lote 32, taxa 0,04, cosseno, "
                           "aquecimento de 1 epoca, decaimento 4e-5, corte 10, semente 42, mesmo pacote e mesma cabeca",
            },
            "precisao_mista": gpu,
            "seed": SEED,
            "limite_smoke": config["limite"],
            "torch": torch.__version__,
            "bibliotecas": {m: version(m) for m in ("torchvision", "pycocotools")
                            + (("effdet", "timm") if args.detector == "efficientdet" else ())},
            "gpu": torch.cuda.get_device_name(0) if gpu else None,
            "cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "uso_gpu_pct": monitor.resumo("gpu_pct"),
            "uso_cpu_pct": monitor.resumo("cpu_pct"),
            "duracao_s": round(duracao + time.time() - inicio_sessao),
            "best_epoca": melhor["epoca"],
            "best_sha256": sha256(melhor_pt) if melhor_pt.exists() else None,
            "metricas_validacao_do_treino": historico[-1] if historico else None,
            "nota": "mAP da validacao do treino (2.000 imagens do train claro, 10 classes, pycocotools), com os "
                    "pesos da media movel. Nao se compara com nenhuma run. Criterio fixado antes do treino: substitui o treino de "
                    "14/11 se o mAP de validacao passar de 0,1423 (o best do treino de 14/11, epoca 33).",
        }
        (pasta / "manifest_treino.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")

    carregador_val = torch.utils.data.DataLoader(validacao, batch_size=lote, shuffle=False, **carga)
    try:
        for epoca in range(inicio_epoca, epocas):
            rede.train()
            if hasattr(det, "bench"):
                det.bench.train()
            gerador = torch.Generator().manual_seed(SEED + epoca)
            carregador = torch.utils.data.DataLoader(treino, batch_size=lote, shuffle=True, drop_last=True,
                                                     generator=gerador, **carga)
            t0, soma, n_soma = time.time(), {}, 0
            for it, (x, alvo) in enumerate(carregador):
                for g in otimizador.param_groups:
                    g["lr"] = taxa * fator_taxa(r, passo, epoca, n_iter, epocas)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=gpu):
                    total, partes = det.perdas(x, alvo, dispositivo)
                if not torch.isfinite(total):
                    raise SystemExit(f"perda não finita na época {epoca + 1}, iteração {it + 1}: {partes}")
                otimizador.zero_grad(set_to_none=True)
                escala.scale(total).backward()
                if r["corte_gradiente"]:
                    escala.unscale_(otimizador)
                    torch.nn.utils.clip_grad_norm_(parametros, r["corte_gradiente"])
                escala.step(otimizador)
                escala.update()
                media.update(rede)
                passo += 1
                for k, v in partes.items():
                    soma[k] = soma.get(k, 0.0) + v.item()
                n_soma += 1
                if (it + 1) % 100 == 0 or it + 1 == n_iter:
                    ritmo = (it + 1) * lote / (time.time() - t0)
                    print(f"época {epoca + 1}/{epocas} | iter {it + 1}/{n_iter} | perda {float(total):.3f} | "
                          f"lr {otimizador.param_groups[0]['lr']:.5f} | {ritmo:.1f} img/s", flush=True)
                    if epoca == inicio_epoca and it + 1 == 200:
                        por_epoca = n_iter * lote / ritmo
                        print(f">>> PREVISÃO: {por_epoca / 60:.0f} min por época sem a validação, "
                              f"{por_epoca * (epocas - inicio_epoca) / 3600:.1f} h para as {epocas - inicio_epoca} "
                              f"épocas que faltam", flush=True)
            segundos_treino = time.time() - t0
            t1 = time.time()
            metricas = validar(det, carregador_val, gt, dispositivo)
            linha = {"epoca": epoca + 1, "segundos_treino": round(segundos_treino, 1),
                     "segundos_validacao": round(time.time() - t1, 1), "lr_final": otimizador.param_groups[0]["lr"],
                     **{k: round(v / n_soma, 4) for k, v in soma.items()}, **metricas}
            historico.append(linha)
            if metricas["mAP"] > melhor["mAP"]:
                melhor = {"epoca": epoca + 1, "mAP": metricas["mAP"]}
                torch.save(media.module.state_dict(), pasta / "weights" / "best.pt")  # pesos da media movel
            temporario = pasta / "weights" / "last.pt.tmp"
            torch.save({"config": config, "modelo": rede.state_dict(), "media_movel": media.module.state_dict(), "otimizador": otimizador.state_dict(),
                        "escala": escala.state_dict(), "epoca": epoca + 1, "passo": passo, "melhor": melhor,
                        "historico": historico, "duracao_s": duracao + time.time() - inicio_sessao}, temporario)
            os.replace(temporario, pasta / "weights" / "last.pt")
            escrever_manifest()
            print(f"=== época {epoca + 1}: {segundos_treino / 60:.1f} min de treino, "
                  f"{linha['segundos_validacao'] / 60:.1f} de validação | perdas "
                  + ", ".join(f"{k} {v / n_soma:.3f}" for k, v in soma.items())
                  + f" | validação: mAP {metricas['mAP']:.4f}, mAP50 {metricas['mAP_50']:.4f}, "
                    f"{metricas['caixas']} caixas | melhor até agora: época {melhor['epoca']}", flush=True)
            if config["parar_apos"] and epoca + 1 >= config["parar_apos"]:
                break
    finally:
        monitor.fim.set()
    print(f"Fim. Pasta: {pasta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
