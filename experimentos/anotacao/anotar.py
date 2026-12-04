"""Anotacao do tipo de degradacao: por imagem, com mais de um rotulo por imagem.

Mostra uma imagem por vez e grava a resposta a cada imagem confirmada. Da para
fechar a qualquer momento: ao abrir de novo, continua da primeira imagem ainda
nao anotada.

    python experimentos/anotacao/anotar.py --anotador arthur

Teclas:
    1 nevoa   2 rastro   3 gota na lente   4 reflexo
    0 descartar (sem chuva visivel)        D duvida (rever depois)
    Enter ou espaco   confirma e avanca
    <- ou Backspace   volta uma (sem salvar o que nao foi confirmado)
    ->                avanca, so por imagens ja anotadas (revisao)
    Esc ou Q          sai (o que foi confirmado ja esta salvo)

Imagem confirmada sem nenhum tipo marcado e' resposta ("chuva sem nenhum dos
tres") e nao se confunde com imagem ainda nao vista, que nao tem linha no CSV.

A anotacao e' cega: a janela so mostra a imagem, sem deteccao nem metadado, e
cada anotador grava no proprio CSV (resultados/anotacao/<anotador>.csv), sem
ler o de ninguem. E' o que deixa o kappa de Cohen honesto. A ordem e'
embaralhada com a semente do projeto, igual para todo anotador e toda sessao,
para nao anotar em sequencia imagens parecidas.

O tempo gasto em cada imagem vai no CSV, para medir o custo real da anotacao
pela mediana.
"""

import argparse
import csv
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CONJUNTOS, SEED, imagens  # noqa: E402

# campo do CSV -> (tecla, texto na tela). Os tres tipos de degradacao, mais o
# reflexo, atributo secundario que o protocolo do artigo promete registrar. O
# outro, pouca luz, sai do timeofday do BDD100K e nao e' anotado. O que conta em
# cada rotulo esta em criterios.md, ao lado deste arquivo.
ROTULOS = {
    "nevoa": ("1", "névoa"),
    "rastro": ("2", "rastro"),
    "gota": ("3", "gota na lente"),
    "reflexo": ("4", "reflexo"),
    "descartar": ("0", "descartar"),
    "duvida": ("D", "dúvida"),
}
CAMPOS = list(ROTULOS)
COLUNAS = ["image_id", "file_name", *CAMPOS, "segundos", "anotado_em"]

TECLAS = {ord(c): campo for campo, (t, _) in ROTULOS.items() for c in {t.lower(), t.upper()}}
CONFIRMAR = {13, 10, 32}
VOLTAR = {8, 127, 2424832, 65361}  # backspace; seta esquerda no Windows e no Linux
AVANCAR = {2555904, 65363}         # seta direita no Windows e no Linux
SAIR = {27, ord("q"), ord("Q")}

JANELA = "anotacao"
ALTURA_LEGENDA = 100
CINZA, BRANCO, VERDE, VERMELHO, AMARELO = (130, 130, 130), (235, 235, 235), (90, 220, 90), (240, 80, 80), (240, 210, 60)
COR_MARCADO = {"descartar": VERMELHO, "duvida": AMARELO}


def carregar(saida: Path) -> dict:
    """Linhas ja confirmadas, por image_id."""
    if not saida.exists():
        return {}
    with open(saida, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames != COLUNAS:
            raise SystemExit(f"{saida} tem colunas {leitor.fieldnames}, esperado {COLUNAS}. "
                             "Nao misturo formatos: renomeie o arquivo antigo.")
        return {linha["image_id"]: linha for linha in leitor}


def salvar(saida: Path, feitas: dict) -> str:
    """Regrava o CSV inteiro de forma atomica. Devolve mensagem de erro ou ''.

    Escreve num temporario e troca, para que o arquivo nunca fique pela metade
    se o programa cair no meio. Ordenado por image_id, para o diff do git sair
    limpo.
    """
    saida.parent.mkdir(parents=True, exist_ok=True)
    temporario = saida.with_suffix(".csv.tmp")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, COLUNAS)
        escritor.writeheader()
        escritor.writerows(sorted(feitas.values(), key=lambda r: int(r["image_id"])))
    try:
        os.replace(temporario, saida)
    except PermissionError:
        # no Windows, o Excel trava o arquivo aberto; o que esta em memoria nao
        # se perde, e a proxima confirmacao tenta de novo
        return "NÃO SALVOU: feche o CSV se ele estiver aberto em outro programa"
    return ""


class Sessao:
    """Em que imagem a anotacao esta e o que ja foi confirmado. Nao desenha nada."""

    def __init__(self, linhas: list[dict], saida: Path):
        self.linhas = linhas
        self.saida = saida
        self.feitas = carregar(saida)
        self.erro = ""
        pendentes = [k for k, l in enumerate(linhas) if l["image_id"] not in self.feitas]
        self.i = pendentes[0] if pendentes else len(linhas) - 1
        self._abrir()

    @property
    def atual(self) -> dict:
        return self.linhas[self.i]

    @property
    def salvos(self) -> set:
        """Rotulos confirmados da imagem atual, vazio se ainda nao foi anotada."""
        linha = self.feitas.get(self.atual["image_id"])
        return {c for c in CAMPOS if linha and linha[c] == "1"}

    def _abrir(self):
        self.marcados = self.salvos
        self.inicio = time.monotonic()

    def tecla(self, k: int) -> bool:
        """Processa uma tecla. Devolve False quando e' para sair."""
        if k in SAIR:
            return False
        if k in TECLAS:
            self.marcados ^= {TECLAS[k]}
        elif k in CONFIRMAR:
            self._confirmar()
        elif k in VOLTAR and self.i > 0:
            self.i -= 1
            self._abrir()
        elif k in AVANCAR and self.atual["image_id"] in self.feitas and self.i < len(self.linhas) - 1:
            self.i += 1
            self._abrir()
        return True

    def _confirmar(self):
        l = self.atual
        anterior = float(self.feitas.get(l["image_id"], {}).get("segundos", 0))
        self.feitas[l["image_id"]] = {
            "image_id": l["image_id"],
            "file_name": l["file_name"],
            **{c: "1" if c in self.marcados else "0" for c in CAMPOS},
            # soma as visitas: revisar uma imagem tambem e' custo de anotacao
            "segundos": f"{anterior + time.monotonic() - self.inicio:.1f}",
            "anotado_em": datetime.now().isoformat(timespec="seconds"),
        }
        self.erro = salvar(self.saida, self.feitas)
        if self.i < len(self.linhas) - 1:
            self.i += 1
        self._abrir()


def _fonte(tamanho: int):
    try:
        return ImageFont.truetype("arial.ttf", tamanho)
    except OSError:
        return ImageFont.load_default(size=tamanho)


FONTE, FONTE_PEQUENA = _fonte(20), _fonte(17)


def compor(bgr: np.ndarray, s: Sessao) -> np.ndarray:
    """Imagem intacta em cima, legenda embaixo: a legenda nunca cobre a cena.

    O texto sai pelo PIL porque a fonte do OpenCV nao tem acento.
    """
    largura = bgr.shape[1]
    legenda = Image.new("RGB", (largura, ALTURA_LEGENDA), (28, 28, 28))
    d = ImageDraw.Draw(legenda)
    n = len(s.linhas)

    if len(s.feitas) == n:
        topo = f"Todas as {n} imagens anotadas. ← revisa, Esc sai."
    else:
        topo = f"Imagem {s.i + 1} de {n}    {len(s.feitas)} anotadas    {s.atual['file_name']}"
    d.text((12, 8), topo, font=FONTE, fill=BRANCO)
    if s.atual["image_id"] not in s.feitas:
        situacao, cor = "não confirmada", CINZA
    elif s.marcados == s.salvos:
        situacao, cor = "salva", VERDE
    else:
        situacao, cor = "alterada: Enter para salvar", AMARELO
    if s.erro:
        situacao, cor = s.erro, VERMELHO
    d.text((largura - 12 - d.textlength(situacao, font=FONTE), 8), situacao, font=FONTE, fill=cor)

    x = 12
    for campo, (t, texto) in ROTULOS.items():
        rotulo = f"[{t}] {texto}"
        marcado = campo in s.marcados
        d.text((x, 40), rotulo, font=FONTE, fill=COR_MARCADO.get(campo, VERDE) if marcado else CINZA,
               stroke_width=1 if marcado else 0)
        x += d.textlength(rotulo, font=FONTE) + 28

    d.text((12, 72), "Enter ou espaço: confirma e avança    ← ou Backspace: volta    "
                     "→: avança nas já anotadas    Esc: sai", font=FONTE_PEQUENA, fill=CINZA)
    return np.vstack([bgr, np.asarray(legenda)[..., ::-1]])


def _escala_inicial(altura: int) -> float:
    """Reduz a janela so se ela nao couber na tela (notebook de 768 px de altura)."""
    try:
        import tkinter
        raiz = tkinter.Tk()
        tela = raiz.winfo_screenheight()
        raiz.destroy()
    except Exception:
        return 1.0
    return min(1.0, 0.85 * tela / altura)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--anotador", required=True, help="nome curto, vira o nome do CSV (ex.: arthur)")
    p.add_argument("--conjunto", default="chuva_val_completo",
                   help="CSV em resultados/conjuntos, sem extensao (padrao: as 738 de chuva da val)")
    args = p.parse_args()

    anotador = args.anotador.lower()
    if not re.fullmatch(r"[a-z0-9_-]+", anotador):
        p.error("--anotador: so letras sem acento, numeros, _ e -")
    pasta = imagens()
    if not pasta.exists():
        print(f"Nao achei as imagens em {pasta}. Confira se a pasta 100k/val foi copiada.")
        return 1

    with open(CONJUNTOS / f"{args.conjunto}.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    random.Random(SEED).shuffle(linhas)
    saida = ANOTACAO / f"{anotador}.csv"
    s = Sessao(linhas, saida)
    print(f"{len(s.feitas)} de {len(linhas)} ja anotadas. Gravando em {saida}")

    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    carregada, bgr, redesenhar = None, None, True
    while True:
        if s.i != carregada:
            caminho = pasta / s.atual["file_name"]
            bgr = cv2.imread(str(caminho))
            if bgr is None:
                raise FileNotFoundError(f"nao consegui ler {caminho}")
            if carregada is None:
                f = _escala_inicial(bgr.shape[0] + ALTURA_LEGENDA)
                cv2.resizeWindow(JANELA, int(bgr.shape[1] * f), int((bgr.shape[0] + ALTURA_LEGENDA) * f))
            carregada = s.i
        if redesenhar:
            cv2.imshow(JANELA, compor(bgr, s))
            redesenhar = False
        k = cv2.waitKeyEx(100)
        if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
            break  # fechou no X
        if k == -1:
            continue
        if not s.tecla(k):
            break
        redesenhar = True

    cv2.destroyAllWindows()
    print(f"{len(s.feitas)} de {len(linhas)} anotadas. Salvo em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
