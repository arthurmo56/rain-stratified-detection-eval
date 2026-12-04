"""Folhas dos casos extremos: verdade e predicao dos tres detectores, por imagem.

Serve para olhar de perto o que o detector marca e o que ele toma por objeto.
Cada folha junta, numa imagem so, a foto original e as caixas dos tres
detectores, com as cores do ver_imagem.py. Cada folha e' lida a olho e a
leitura vai para leitura_arthur.md; essa leitura e' o resultado qualitativo.

Nao roda detector: desenha as predicoes gravadas nas runs sem deraining, com
score >= 0,3, que sao as mesmas que a avaliacao usou.

Quais imagens:
- os exemplos escolhidos a mao (EXEMPLOS), com nome no BDD100K;
- em cada estrato exclusivo da chuva e no controle, as imagens com mais
  objetos medios e grandes sem caixa nenhuma, somando os tres detectores. O
  objeto pequeno fica de fora de proposito: ele some em toda imagem, com chuva
  ou sem, e escolher por ele traria so ruas cheias de carros distantes;
- no mesmo recorte, as imagens com mais caixas no fundo (IoU < 0,1 com toda a
  verdade), como as gotas marcadas como bird.
A conta de cada imagem vem do erros_por_imagem.csv (decompor_erros.py).

    python experimentos/deteccao/folhas_casos.py resultados/runs/<run_id> [...]

As folhas ficam em resultados/figuras/casos_extremos/, fora do git (imagens do
BDD100K). A lista escolhida vai para casos_extremos.csv, versionado. O
leitura_arthur.md so e' criado se ainda nao existir: nunca sobrescreve a leitura.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, FIGURAS, RESULTADOS, base, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE  # noqa: E402
from deteccao.avaliar_tipos import TIPOS, ler_rotulos  # noqa: E402
from deteccao.ver_imagem import caixas_da_verdade, desenhar  # noqa: E402

DETECTORES = {"yolo11n": "YOLO11n", "efficientdet": "EfficientDet-D0", "fasterrcnn": "Faster R-CNN"}
RECORTES = ["sem_tipo", "so_gota", "so_nevoa", "combinacao", "controle"]
POR_CRITERIO = 2
# exemplos escolhidos a mao, com nome no BDD100K
EXEMPLOS = ["c595de6c-1fe5d3df.jpg", "b9d34460-eb5b8d34.jpg", "c5d864fa-20290c25.jpg", "c038cdca-4df5e979.jpg"]
SAIDA = FIGURAS / "casos_extremos"
LEITURA = RESULTADOS / "casos_extremos" / "leitura_arthur.md"
ROTULOS_EXTRA = ("reflexo",)


def ler_erros(arquivo: Path, runs: dict) -> dict:
    """image_id -> dados da imagem e contagem de cada detector, so das runs pedidas."""
    imagens = {}
    with open(arquivo, encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if l["run_id"] not in runs:
                continue
            i = imagens.setdefault(int(l["image_id"]), {k: l[k] for k in ("file_name", "grupo", "estrato", "timeofday")}
                                   | {"por_detector": {}})
            i["por_detector"][l["detector"]] = {k: int(l[k]) for k in ("n_medio_grande", "sem_caixa_medio_grande",
                                                                     "caixas_no_fundo")}
    for i, d in imagens.items():
        if set(d["por_detector"]) != set(DETECTORES):
            raise SystemExit(f"imagem {i}: faltam detectores em {arquivo.name}; passe as tres runs sem deraining")
    return imagens


def soma(d: dict, campo: str) -> int:
    return sum(v[campo] for v in d["por_detector"].values())


def escolher(imagens: dict) -> list[tuple[int, str]]:
    """(image_id, motivo) na ordem das folhas."""
    por_nome = {d["file_name"]: i for i, d in imagens.items()}
    faltando = [n for n in EXEMPLOS if n not in por_nome]
    if faltando:
        raise SystemExit(f"exemplos fora do conjunto das runs: {faltando}")
    escolha = [(por_nome[n], "exemplo de Arthur") for n in EXEMPLOS]
    usadas = {i for i, _ in escolha}
    criterios = [("medios e grandes sem caixa", "sem_caixa_medio_grande"), ("caixas no fundo", "caixas_no_fundo")]
    for recorte in RECORTES:
        candidatas = [i for i, d in imagens.items() if d["estrato"] == recorte]
        for motivo, campo in criterios:
            ordem = sorted(candidatas, key=lambda i: (-soma(imagens[i], campo), i))
            novas = [i for i in ordem if i not in usadas and soma(imagens[i], campo) > 0][:POR_CRITERIO]
            escolha += [(i, f"{recorte}: mais {motivo}") for i in novas]
            usadas.update(novas)
    return escolha


def predicoes_por_imagem(runs: dict, ids: set[int]) -> dict:
    """detector -> image_id -> caixas (category_id, x, y, w, h, score) com score >= LIMIAR_DESCARTE."""
    saida = {}
    for pasta, manifest in runs.values():
        caixas = defaultdict(list)
        for d in json.loads((pasta / "predictions.json").read_text(encoding="utf-8")):
            if d["image_id"] in ids and d["score"] >= LIMIAR_DESCARTE:
                caixas[d["image_id"]].append((d["category_id"], *d["bbox"], d["score"]))
        saida[manifest["detector"]] = caixas
    return saida


def folha(bgr, verdade, predicoes: dict, cabecalho: str):
    """Grade 2x2: a foto sem nada e as caixas de cada detector."""
    original = bgr.copy()
    cv2.rectangle(original, (0, 0), (original.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(original, cabecalho, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    paineis = [original] + [desenhar(bgr, verdade, predicoes[d], f"{nome}, score >= {LIMIAR_DESCARTE}")
                            for d, nome in DETECTORES.items()]
    return cv2.vconcat([cv2.hconcat(paineis[:2]), cv2.hconcat(paineis[2:])])


def rotulos_de(r: dict | None) -> str:
    if r is None:
        return "sem anotação"
    if r["descartar"]:
        return "descartada"
    marcados = [t.replace("nevoa", "névoa") for t in (*TIPOS, *ROTULOS_EXTRA) if r.get(t)]
    return ", ".join(marcados) or "nenhum tipo"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs=3, type=Path, help="as tres runs sem deraining do mesmo conjunto")
    p.add_argument("--anotador", default="arthur")
    args = p.parse_args()

    runs = {}
    for pasta in args.runs:
        m = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
        if m["preprocessamento"] != "nenhum":
            raise SystemExit(f"{m['run_id']}: as folhas usam as runs sem deraining")
        runs[m["run_id"]] = (pasta, m)
    manifests = [m for _, m in runs.values()]
    if {m["detector"] for m in manifests} != set(DETECTORES) or len({m["subconjunto"] for m in manifests}) > 1:
        raise SystemExit("passe uma run de cada detector, do mesmo conjunto")

    subconjunto = manifests[0]["subconjunto"]
    imagens = ler_erros(tabela("erros_por_imagem.csv", subconjunto), runs)
    escolha = escolher(imagens)
    predicoes = predicoes_por_imagem(runs, {i for i, _ in escolha})
    b = base(subconjunto)
    doc = json.loads(b["verdade"].read_text(encoding="utf-8"))
    rotulos = ler_rotulos(ANOTACAO / f"{args.anotador}.csv")
    with open(ANOTACAO / f"{args.anotador}.csv", encoding="utf-8") as f:  # reflexo nao entra nos estratos
        for l in csv.DictReader(f):
            if int(l["image_id"]) in rotulos:
                rotulos[int(l["image_id"])]["reflexo"] = l["reflexo"] == "1"

    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for n, (i, motivo) in enumerate(escolha, 1):
        d = imagens[i]
        bgr = cv2.imread(str(b["imagens"] / d["file_name"]))
        if bgr is None:
            raise SystemExit(f"o cv2 nao conseguiu ler {d['file_name']}")
        cabecalho = f"{n:02d}  {d['file_name']}  {d['estrato']}  {d['timeofday']}  ({motivo})"
        destino = SAIDA / f"{n:02d}-{Path(d['file_name']).stem}.jpg"
        cv2.imwrite(str(destino), folha(bgr, caixas_da_verdade(doc, i), {k: predicoes[k][i] for k in DETECTORES},
                                        cabecalho), [cv2.IMWRITE_JPEG_QUALITY, 90])
        linha = {"folha": n, "file_name": d["file_name"], "image_id": i, "grupo": d["grupo"],
                 "estrato": d["estrato"], "rotulos_arthur": rotulos_de(rotulos.get(i)) if d["grupo"] == "chuva" else "",
                 "timeofday": d["timeofday"], "motivo": motivo}
        for det in DETECTORES:
            linha.update({f"{k}_{det}": v for k, v in d["por_detector"][det].items()})
        linhas.append(linha)

    selecao = tabela("casos_extremos.csv", subconjunto)
    with open(selecao, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    if LEITURA.exists():
        print(f"{LEITURA.relative_to(RESULTADOS.parent)} ja existe: nao mexi na leitura")
    else:
        LEITURA.parent.mkdir(parents=True, exist_ok=True)
        LEITURA.write_text(modelo_de_leitura(linhas, selecao), encoding="utf-8")
        print(f"modelo de leitura em {LEITURA.relative_to(RESULTADOS.parent)}")
    print(f"{len(linhas)} folhas em {SAIDA.relative_to(RESULTADOS.parent)}, lista em {selecao.name}")
    return 0


def modelo_de_leitura(linhas: list[dict], selecao: Path) -> str:
    texto = [
        "# Leitura dos casos extremos",
        "",
        f"Uma seção por folha de `resultados/figuras/casos_extremos/`. A escolha e as contagens estão em "
        f"`{selecao.relative_to(RESULTADOS.parent).as_posix()}`, gerados pelo `experimentos/deteccao/folhas_casos.py`.",
        "",
        "Cada folha tem a foto original e as caixas dos três detectores, com score a partir de 0,3. Verde é "
        "verdade no mAP, cinza é verdade fora dele, magenta é predição avaliada e laranja é predição de classe "
        "sem equivalente.",
        "",
        "Para cada caso, anotar o que se vê nos objetos perdidos e nas caixas no fundo: atrás de uma gota, "
        "na névoa, no escuro, cortado na borda, pequeno demais, ou nada de estranho.",
        "",
    ]
    for l in linhas:
        contas = " / ".join(f"{l[f'sem_caixa_medio_grande_{d}']} de {l[f'n_medio_grande_{d}']}" for d in DETECTORES)
        fundo = " / ".join(str(l[f"caixas_no_fundo_{d}"]) for d in DETECTORES)
        rotulos = f", rótulos de Arthur: {l['rotulos_arthur']}" if l["rotulos_arthur"] else ""
        texto += [
            f"## {l['folha']:02d} · {l['file_name']}",
            "",
            f"- Por que está aqui: {l['motivo']}. Recorte {l['estrato']}{rotulos}, {l['timeofday']}.",
            f"- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): {contas}.",
            f"- Caixas no fundo: {fundo}.",
            "",
            "O que vejo:",
            "",
        ]
    return "\n".join(texto)


if __name__ == "__main__":
    sys.exit(main())
