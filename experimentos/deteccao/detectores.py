"""Os tres detectores do estudo atras de uma interface unica.

Cada detector recebe uma imagem BGR (como o cv2 le) e devolve uma lista de
deteccoes (category_id, x, y, w, h, score): category_id nos ids do COCO (1 a 90)
e a caixa no formato COCO (canto superior esquerdo, largura, altura), em pixels
da imagem original.

Os tres usam os pesos COCO publicados, na configuracao publicada. O
mapeamento para as classes do BDD100K nao acontece aqui: entra so na avaliacao,
sobre as mesmas predicoes.

Os tres aceitam tambem os pesos de um fine-tune no BDD100K, na mesma
configuracao. As 10 classes do treino sao traduzidas pelo nome para os ids do
COCO, para a avaliacao ser a mesma; rider e traffic sign, que o COCO nao tem,
saem depois do NMS, como as classes sem equivalente saem na avaliacao.
E' outra familia de runs, que nao se compara as runs COCO.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import PESOS, PESOS_FINETUNE, REPO, TREINOS  # noqa: E402
from deteccao.coco import COCO80_PARA_ID, NOMES_COCO  # noqa: E402

# Regra do desafio COCO: no maximo 100 deteccoes por imagem. Aplicada aos tres,
# para que nenhum ganhe revocacao por devolver mais caixas.
MAX_DET = 100

# Pesos baixados pelo torch (torchvision, effdet) ficam em PESOS, junto do
# yolo11n.pt, fora do repositorio, em vez de no cache do usuario.
torch.hub.set_dir(str(PESOS / "torch"))

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


def _checkpoint_do_hub(url: str) -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name


def _xyxy_para_coco(caixas: torch.Tensor, scores: torch.Tensor, ids: list[int | None]) -> list:
    """Caixas xyxy para o formato COCO. Id None e' classe do fine-tune sem
    equivalente no COCO: sai aqui, depois do NMS e do limite de MAX_DET."""
    saida = []
    for (x1, y1, x2, y2), s, c in zip(caixas.tolist(), scores.tolist(), ids):
        if c is not None:
            saida.append((c, x1, y1, x2 - x1, y2 - y1, s))
    return saida


_ID_COCO = {n: c for c, n in NOMES_COCO.items()}


class _FineTune:
    """O best.pt de um fine-tune no BDD100K, em pesos/finetune/<treino_id>/ dentro
    do repositorio (PESOS_FINETUNE), conferido contra o hash, o detector e as
    classes do manifest_treino.json.

    para_coco leva o indice da classe no treino (a partir de 0) ao id do COCO, pelo
    nome; None nas classes sem equivalente no COCO.
    """

    # classes do BDD100K que o COCO nao tem e que a avaliacao deixa de fora
    SEM_COCO = {"rider", "traffic sign"}

    def __init__(self, treino: str, detector: str):
        self.checkpoint = PESOS_FINETUNE / treino / "best.pt"
        arquivo = TREINOS / treino / "manifest_treino.json"
        manifest = json.loads(arquivo.read_text(encoding="utf-8"))
        if manifest["detector"] != detector:
            raise SystemExit(f"o treino {treino} e' do {manifest['detector']}, nao do {detector}")
        if hashlib.sha256(self.checkpoint.read_bytes()).hexdigest() != manifest["best_sha256"]:
            raise SystemExit(f"{self.checkpoint} nao e' o best.pt do treino {treino}")
        self.nomes = manifest["nomes_no_treino"]
        self.para_coco = [_ID_COCO.get(n) for n in self.nomes]
        sem_coco = {n for n in self.nomes if n not in _ID_COCO}
        assert sem_coco == self.SEM_COCO, f"classes sem equivalente no COCO: {sorted(sem_coco)}"
        self.descricao = {
            "checkpoint_origem": f"fine-tune {treino} ({arquivo.relative_to(REPO).as_posix()})",
            "classes_do_modelo": self.nomes,
            "fora_das_predicoes": f"{', '.join(sorted(sem_coco))}: sem equivalente no COCO, saem depois do "
                                  f"NMS e do limite de {MAX_DET} deteccoes",
        }

    def estado(self) -> dict:
        return torch.load(self.checkpoint, map_location="cpu", weights_only=True)


class YOLO11n:
    """YOLO11n da Ultralytics, pesos COCO publicados, na configuracao de validacao.

    O mAP publicado (39,5 no COCO val2017) sai do validador da Ultralytics, que
    difere da predicao: limiar 0,001 em vez de 0,25, NMS com mais de um rotulo
    por caixa e entrada retangular com meio passo de folga. Aqui se reproduz a
    validacao, imagem a imagem, com as funcoes da propria biblioteca (conferido
    no codigo da ultralytics 8.4.177):

    - load_image: lado maior a 640, mantendo a proporcao (INTER_LINEAR);
    - set_rectangle: forma ceil(proporcao * 640 / 32 + 0,5) * 32, que da' 384x672
      nas imagens 1280x720 do BDD100K. Como todas tem a mesma proporcao, o
      tamanho do lote da validacao nao mudaria a forma;
    - LetterBox sem ampliar, centralizado, preenchimento 114;
    - non_max_suppression com multi_label=True, como o DetectionValidator.

    Com treino=<treino_id>, carrega o best.pt do fine-tune (_FineTune).
    """

    ENTRADA = 640
    LIMIAR = 0.001
    NMS = 0.7
    FOLGA = 0.5  # pad do dataset de validacao, em passos da rede

    def __init__(self, treino: str | None = None):
        import ultralytics
        from ultralytics.data.augment import LetterBox
        from ultralytics.nn.autobackend import AutoBackend
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes

        ft = _FineTune(treino, "yolo11n") if treino else None
        if ft is None:
            self.checkpoint = PESOS / "yolo11" / "yolo11n.pt"
            # sha256 conferido contra o digest do asset no GitHub em 15/10/2026
            origem = {"checkpoint_origem": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"}
        else:
            self.checkpoint, origem = ft.checkpoint, ft.descricao
        self.modelo = AutoBackend(self.checkpoint, device=torch.device(DISPOSITIVO), fp16=False, fuse=True,
                                  verbose=False).eval()
        self.passo = int(self.modelo.stride)

        # indice da rede -> id do COCO, pelo nome
        nomes = [self.modelo.names[i] for i in range(len(self.modelo.names))]
        if ft is None:
            assert nomes == [NOMES_COCO[c] for c in COCO80_PARA_ID], "ordem das classes do YOLO11n difere do COCO"
            self._para_coco = list(COCO80_PARA_ID)
        else:
            assert nomes == ft.nomes, "classes do best.pt diferem das do manifest do treino"
            self._para_coco = ft.para_coco
        self._letterbox, self._nms, self._escala = LetterBox, non_max_suppression, scale_boxes
        self.descricao = {
            "modelo": f"YOLO11n (ultralytics {ultralytics.__version__})",
            **origem,
            "entrada": f"lado maior {self.ENTRADA}, letterbox retangular com folga de meio passo "
                       f"(384x672 em 1280x720), preenchimento 114, como o validador da Ultralytics",
            "limiar_score": self.LIMIAR,
            "nms_iou": self.NMS,
            "nms_multi_rotulo": True,
            "dispositivo": DISPOSITIVO,
        }

    def detectar(self, bgr: np.ndarray) -> list:
        h0, w0 = bgr.shape[:2]
        n = self.ENTRADA
        r = n / max(h0, w0)
        w, h = min(math.ceil(w0 * r), n), min(math.ceil(h0 * r), n)
        img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR) if r != 1 else bgr

        prop = h0 / w0
        forma = [prop, 1] if prop < 1 else [1, 1 / prop] if prop > 1 else [1, 1]
        forma = (np.ceil(np.array(forma) * n / self.passo + self.FOLGA).astype(int) * self.passo).tolist()
        lb = self._letterbox(new_shape=tuple(forma), scaleup=False)
        par = lb.get_params({"img": img})
        img = lb.apply_image({"img": img}, par)["img"]

        x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)))[None].float() / 255
        with torch.inference_mode():
            pred = self.modelo(x.to(DISPOSITIVO))
        det = self._nms(pred, self.LIMIAR, self.NMS, multi_label=True, max_det=MAX_DET)[0].cpu()
        ids = [self._para_coco[k] for k in det[:, 5].long().tolist()]
        # rede -> imagem original, com o mesmo ratio_pad que o dataset de validacao
        caixas = self._escala(img.shape[:2], det[:, :4], (h0, w0),
                              ratio_pad=((h / h0, w / w0), (par["left"], par["top"])))
        return _xyxy_para_coco(caixas, det[:, 4], ids)


class EfficientDetD0:
    """EfficientDet-D0 com os pesos oficiais do TensorFlow portados para PyTorch.

    O pre-processamento e' o da propria biblioteca effdet (redimensiona mantendo
    a proporcao, preenche com a media, normaliza pela media e desvio do
    ImageNet), para nao reimplementar e errar um detalhe.

    Com treino=<treino_id>, a rede tem a ultima camada com as classes do treino
    e carrega o best.pt do fine-tune (_FineTune). A saida do effdet numera as
    classes a partir de 1: no COCO, isso ja' e' o id do COCO.
    """

    def __init__(self, treino: str | None = None):
        from effdet import create_model
        from effdet.data import resolve_input_config
        from effdet.data.transforms import transforms_coco_eval

        ft = _FineTune(treino, "efficientdet") if treino else None
        if ft is None:
            self.modelo = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True)
            self.checkpoint = _checkpoint_do_hub(self.modelo.config.url)
            origem = {"checkpoint_origem": self.modelo.config.url}
            self._para_coco = None
        else:
            self.modelo = create_model("tf_efficientdet_d0", bench_task="predict", num_classes=len(ft.nomes),
                                       pretrained=False, pretrained_backbone=False)
            self.modelo.model.load_state_dict(ft.estado())
            self.checkpoint, origem, self._para_coco = ft.checkpoint, ft.descricao, ft.para_coco
        self.modelo.eval().to(DISPOSITIVO)
        cfg = resolve_input_config({}, model_config=self.modelo.config)
        self.transforma = transforms_coco_eval(
            cfg["input_size"][-2:], interpolation=cfg["interpolation"], use_prefetcher=True,
            fill_color=cfg["fill_color"], mean=cfg["mean"], std=cfg["std"])
        self.media = torch.tensor([v * 255 for v in cfg["mean"]]).view(3, 1, 1)
        self.desvio = torch.tensor([v * 255 for v in cfg["std"]]).view(3, 1, 1)
        self.descricao = {
            "modelo": "tf_efficientdet_d0 (effdet)",
            **origem,
            "entrada": f"{cfg['input_size'][-1]}x{cfg['input_size'][-2]}, redimensiona e preenche com a media "
                       f"({cfg['interpolation']})",
            "limiar_score": "nenhum (top 5000 antes do NMS)",
            "nms_iou": 0.5,
            "dispositivo": DISPOSITIVO,
        }

    def detectar(self, bgr: np.ndarray) -> list:
        from PIL import Image

        h, w = bgr.shape[:2]
        x, info = self.transforma(Image.fromarray(bgr[..., ::-1]), {})
        x = ((torch.from_numpy(x).float() - self.media) / self.desvio)[None].to(DISPOSITIVO)
        img_info = {"img_scale": torch.tensor([info["img_scale"]], dtype=torch.float32, device=DISPOSITIVO),
                    "img_size": torch.tensor([[w, h]], dtype=torch.float32, device=DISPOSITIVO)}
        with torch.inference_mode():
            det = self.modelo(x, img_info=img_info)[0].cpu()
        det = det[det[:, 4] > 0]  # linhas zeradas sao preenchimento ate 100
        ids = det[:, 5].long().tolist()
        if self._para_coco:
            ids = [self._para_coco[k - 1] for k in ids]
        return _xyxy_para_coco(det[:, :4], det[:, 4], ids)


class FasterRCNN:
    """Faster R-CNN ResNet-50 FPN do torchvision, pesos COCO_V1, configuracao padrao.

    Com treino=<treino_id>, a rede e' montada como no treino (pesos COCO, com o
    FrozenBatchNorm no backbone, e a ultima camada trocada pelas classes do
    treino mais o fundo) e carrega o best.pt do fine-tune (_FineTune). O rotulo
    0 e' o fundo e nunca sai; no COCO, o rotulo ja' e' o id do COCO.
    """

    def __init__(self, treino: str | None = None):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        pesos = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        self.modelo = fasterrcnn_resnet50_fpn(weights=pesos)
        ft = _FineTune(treino, "fasterrcnn") if treino else None
        if ft is None:
            self.checkpoint = _checkpoint_do_hub(pesos.url)
            origem = {"checkpoint_origem": pesos.url}
            self._para_coco = None
        else:
            entradas = self.modelo.roi_heads.box_predictor.cls_score.in_features
            self.modelo.roi_heads.box_predictor = FastRCNNPredictor(entradas, len(ft.nomes) + 1)
            self.modelo.load_state_dict(ft.estado())
            self.checkpoint, origem, self._para_coco = ft.checkpoint, ft.descricao, ft.para_coco
        self.modelo.eval().to(DISPOSITIVO)
        t, roi = self.modelo.transform, self.modelo.roi_heads
        self.descricao = {
            "modelo": "fasterrcnn_resnet50_fpn (torchvision), COCO_V1",
            **origem,
            "entrada": f"lado menor {t.min_size[0]}, lado maior ate {t.max_size}",
            "limiar_score": roi.score_thresh,
            "nms_iou": roi.nms_thresh,
            "dispositivo": DISPOSITIVO,
        }
        assert roi.detections_per_img == MAX_DET

    def detectar(self, bgr: np.ndarray) -> list:
        x = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            out = self.modelo([x.to(DISPOSITIVO)])[0]
        ids = out["labels"].tolist()
        if self._para_coco:
            ids = [self._para_coco[k - 1] for k in ids]
        return _xyxy_para_coco(out["boxes"].cpu(), out["scores"].cpu(), ids)


DETECTORES = {"yolo11n": YOLO11n, "efficientdet": EfficientDetD0, "fasterrcnn": FasterRCNN}
