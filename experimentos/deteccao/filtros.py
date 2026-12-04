"""Filtros aplicados a toda imagem do conjunto, chuva e controle, antes do detector.

Os tres mexem so na luminancia (canal Y do YCrCb): borda, ruido e a textura da
chuva estao quase todos no brilho, e filtrar cada canal de cor em separado cria
franja colorida na borda. A imagem sai do mesmo tamanho; o detector a
redimensiona depois, como sempre. Os valores sao em px da imagem original.

- nitidez: mascara de nitidez. Soma a imagem a diferenca entre ela e uma
  versao desfocada. Configuracao fixada antes de qualquer run: desvio 2,0 px,
  forca 1,0, limiar 3 niveis.
- gaussiano: desfoque gaussiano. O valor e' o desvio, em px.
- mediana: filtro da mediana. O valor e' o lado da janela quadrada, em
  px, impar.

O val e' o conjunto de teste do estudo, e escolher o valor olhando nele seria
ajustar no teste. O valor do gaussiano e da mediana sai da varredura em imagens
de chuva do train (varredura_filtros.py), com regra fixada antes de rodar.
"""

import cv2
import numpy as np

NITIDEZ_SIGMA = 2.0  # desvio do desfoque gaussiano, em px da imagem original
NITIDEZ_FORCA = 1.0  # peso do detalhe somado de volta
NITIDEZ_LIMIAR = 3  # diferenca menor que isso (escala de 0 a 255) nao e' realcada: poupa ceu e asfalto


def _nitidez(y: np.ndarray, _valor: None) -> np.ndarray:
    y = y.astype(np.float32)
    detalhe = y - cv2.GaussianBlur(y, (0, 0), NITIDEZ_SIGMA)
    detalhe[np.abs(detalhe) < NITIDEZ_LIMIAR] = 0
    return np.clip(np.rint(y + NITIDEZ_FORCA * detalhe), 0, 255).astype(np.uint8)


def _gaussiano(y: np.ndarray, desvio: float) -> np.ndarray:
    borrada = cv2.GaussianBlur(y.astype(np.float32), (0, 0), desvio)
    return np.clip(np.rint(borrada), 0, 255).astype(np.uint8)


def _mediana(y: np.ndarray, janela: float) -> np.ndarray:
    return cv2.medianBlur(np.ascontiguousarray(y), int(janela))


# nome -> funcao no canal Y, nome do parametro no manifest, descricao
FILTROS = {
    "nitidez": (_nitidez, None, "mascara de nitidez (unsharp mask) na luminancia, canal Y do YCrCb"),
    "gaussiano": (_gaussiano, "desvio_px", "desfoque gaussiano na luminancia, canal Y do YCrCb"),
    "mediana": (_mediana, "janela_px", "filtro da mediana na luminancia, canal Y do YCrCb"),
}


def conferir(nome: str, valor: float | None) -> None:
    """Recusa combinacao de filtro e valor que nao faz sentido, antes de carregar o detector."""
    if nome not in FILTROS:
        raise SystemExit(f"filtro {nome} desconhecido: {', '.join(FILTROS)}")
    if nome == "nitidez":
        if valor is not None:
            raise SystemExit("a nitidez tem configuracao fixa: nao passe valor")
        return
    if valor is None or valor <= 0:
        raise SystemExit(f"o filtro {nome} precisa de um valor positivo (--valor)")
    if nome == "mediana" and (valor != int(valor) or int(valor) % 2 == 0 or valor < 3):
        raise SystemExit("a janela da mediana e' um inteiro impar a partir de 3")


def rotulo(nome: str, valor: float | None) -> str:
    """Condicao no run_id: nitidez, gaussiano2, mediana5."""
    return nome if valor is None else f"{nome}{valor:g}"


def descrever(nome: str, valor: float | None) -> dict:
    """O que vai no manifest da run."""
    conferir(nome, valor)
    _, parametro, metodo = FILTROS[nome]
    if nome == "nitidez":
        return {"metodo": metodo, "sigma_px": NITIDEZ_SIGMA, "forca": NITIDEZ_FORCA,
                "limiar_niveis": NITIDEZ_LIMIAR, "aplicado_ao_grupo": "todos"}
    return {"metodo": metodo, "filtro": nome, parametro: valor, "aplicado_ao_grupo": "todos"}


def aplicar(bgr: np.ndarray, nome: str, valor: float | None) -> np.ndarray:
    """Imagem BGR filtrada na luminancia, do mesmo tamanho."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = FILTROS[nome][0](ycc[..., 0], valor)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
