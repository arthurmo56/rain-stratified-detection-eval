"""Base das analises A1 a A4: carrega uma run e grava tabelas por modelo.

Nao roda detector. Le o predictions.json de uma run (carregar() do avaliar.py,
com o mapeamento de classes), monta os estratos exclusivos pela anotacao
(arthur.csv) como o avaliar_tipos.py, e grava cada tabela na pasta da familia
da run (raiz do conjunto para COCO, subpasta do treino para ajuste fino,
`locateanything/`), como as demais tabelas.

Cada script dessas analises recebe run_id(s) e, ao gravar, troca so as
linhas desses run_ids na tabela: rodar uma run nova atualiza a tabela sem
refazer as outras.
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CODIGO_RUN, REPO, SEED, run, tabela  # noqa: E402
from deteccao.avaliar import carregar, conferir_familia, familia, git  # noqa: E402
from deteccao.avaliar_tipos import estrato_exclusivo, ler_rotulos  # noqa: E402
from deteccao.comparar_destino import ESTRATOS, GRUPOS, ler  # noqa: E402

CONJUNTO = "pareado_3para1_sem_descarte.csv"
ANOTADOR = "arthur"
LIMIAR = 0.3  # corte de score principal
REAMOSTRAS = 1000
FAIXAS = ("todos", "pequeno", "medio_grande")


def preparar(run_id: str, conjunto: str = CONJUNTO) -> dict:
    """Tudo o que as analises precisam de uma run: manifest, conjunto, verdade, predicoes e estratos."""
    pasta = run(run_id)
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "concluida":
        raise SystemExit(f"{run_id} nao esta concluida")
    recorte = conjunto if conjunto != manifest["subconjunto"] else None
    imagem, gt, dt, _ = carregar(pasta, manifest, recorte)
    ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in GRUPOS}
    rotulos = ler_rotulos(ANOTACAO / f"{ANOTADOR}.csv")
    faltam = [i for i in ids["chuva"] if i not in rotulos or rotulos[i]["descartar"]]
    if faltam:
        raise SystemExit(f"{run_id}: {len(faltam)} imagens de chuva sem rotulo ou descartadas em {conjunto}")
    estrato = {i: estrato_exclusivo(rotulos[i]) for i in ids["chuva"]}
    # confere com o estrato que o decompor_erros.py gravou para a run, quando a tabela existe
    erros = tabela("erros_por_imagem.csv", conjunto, familia(manifest))
    if erros.exists():
        gravado = {int(l["image_id"]): l["estrato"] for l in ler(erros) if l["run_id"] == run_id}
        if gravado and any(gravado[i] != estrato[i] for i in ids["chuva"]):
            raise SystemExit(f"{run_id}: os estratos de {ANOTADOR}.csv nao batem com os do {erros.name}")
    scores = {d["score"] for d in dt.dataset["annotations"]}
    return {"run_id": run_id, "pasta": pasta, "manifest": manifest, "conjunto": conjunto, "imagem": imagem,
            "gt": gt, "dt": dt, "ids": ids, "estrato": estrato, "com_score": len(scores) > 1,
            "familia": familia(manifest)}


def cabecalho(r: dict) -> dict:
    return {"run_id": r["run_id"], "detector": r["manifest"]["detector"],
            "preprocessamento": r["manifest"]["preprocessamento"]}


def arredondar(v):
    return round(float(v), 4) if isinstance(v, (float, np.floating)) else v


def desdobrar_ic(linha: dict) -> dict:
    """Troca cada par `x_ic95` por `x_ic95_inf` e `x_ic95_sup`."""
    saida = {}
    for k, v in linha.items():
        if k.endswith("_ic95"):
            saida[f"{k}_inf"], saida[f"{k}_sup"] = v
        else:
            saida[k] = v
    return saida


def gravar(nome: str, r: dict, linhas: list[dict], colunas: list[str], extra: dict,
           por_run: dict | None = None) -> Path:
    """Grava `nome` na pasta da familia de `r`, trocando so as linhas dos run_ids de `linhas`.

    Ao lado, `<nome>.json` guarda a origem de cada run (commit, mais o que for
    em `por_run[run_id]`) e, na raiz, conjunto, semente e o que for em `extra`.
    """
    saida = tabela(nome, r["conjunto"], r["familia"])
    novos = {l["run_id"] for l in linhas}
    antigas = []
    if saida.exists():
        antigas = [l for l in ler(saida) if l["run_id"] not in novos]
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        for l in antigas:
            w.writerow(l)
        for l in linhas:
            w.writerow({k: arredondar(v) for k, v in desdobrar_ic(l).items()})
    origem = {}
    if saida.with_suffix(".json").exists():
        origem = json.loads(saida.with_suffix(".json").read_text(encoding="utf-8"))
    runs = {k: v for k, v in origem.get("runs", {}).items()}
    for i in novos:
        runs[i] = {"gerado_em": datetime.now().isoformat(timespec="seconds"),
                   "commit_codigo": git("rev-parse", "HEAD"),
                   "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
                   **(por_run or {}).get(i, {})}
    origem = {"script": extra.pop("script"), "subconjunto": r["conjunto"],
              "anotacao": f"{ANOTADOR}.csv", "reamostras": extra.pop("reamostras", REAMOSTRAS), "semente": SEED,
              **extra, "runs": runs}
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return saida


def conferir_contra(linhas: list[dict], arquivo: Path, chaves: tuple, valores: tuple, tolerancia: float = 5e-5) -> dict:
    """Confere `linhas` com as de uma tabela antiga (mesmo run_id e `chaves`), em `valores`.

    Devolve o resumo da prova: linhas comparadas e a maior diferenca absoluta.
    Aborta na primeira diferenca acima da tolerancia (a tabela antiga tem 4 casas).
    """
    antigas = {tuple(l[k] for k in ("run_id", *chaves)): l for l in ler(arquivo)}
    n, maior = 0, 0.0
    for l in linhas:
        l = desdobrar_ic(l)
        a = antigas.get(tuple(str(l[k]) for k in ("run_id", *chaves)))
        if a is None:
            continue
        for v in valores:
            novo, velho = l[v], a[v]
            if velho == "" or (isinstance(novo, float) and np.isnan(novo)):
                continue
            if np.isnan(float(velho)):
                continue
            d = abs(float(novo) - float(velho))
            maior = max(maior, d)
            n += 1
            if d > tolerancia:
                raise SystemExit(f"NAO REPRODUZ {arquivo.name}: {l['run_id']} {[l[k] for k in chaves]} {v}: "
                                 f"{float(novo):.6f} aqui, {velho} na tabela antiga")
    return {"arquivo": str(arquivo.relative_to(REPO)).replace("\\", "/"), "valores_comparados": n,
            "maior_diferenca_abs": maior}
