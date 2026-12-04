"""Base comum das analises A5 e A6: bootstrap pareado de razoes de somas e gravacao por run.

O bootstrap repete a reamostragem do comparar_destino.py e do comparar_precisao.py,
na mesma ordem de sorteios e com a semente 42, para que a amostra e os intervalos
sejam os mesmos das tabelas atuais:

- grupo: chuva e controle reamostrados com reposicao dentro de cada celula
  scene x timeofday, de forma independente;
- estrato: o estrato reamostrado nas suas celulas e o controle sorteado com a
  mesma contagem por celula; o valor do controle e' a media dos sorteios.

Cada medida e' uma razao de duas somas por imagem (numerador / denominador),
como a cobertura (achados / objetos) ou os erros por imagem (erros / imagens).
Nao roda detector e nao grava nada em resultados/runs/.
"""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CODIGO_RUN, CONJUNTOS, REPO, SEED  # noqa: E402
from deteccao.avaliar import git  # noqa: E402
from deteccao.avaliar_tipos import estratos, ler_rotulos  # noqa: E402
from deteccao.bootstrap import celulas, ic95, reamostrar  # noqa: E402
from deteccao.comparar_destino import ESTRATOS, GRUPOS, REAMOSTRAGEM  # noqa: E402

CONJUNTO = "pareado_3para1_sem_descarte.csv"
PASTA_CODIGO = REPO / "experimentos" / "analise"
PEQUENO, MEDIO = 32 ** 2, 96 ** 2  # faixas de area do COCO, como no decompor_erros.py
CASAS = 5


def ler_csv(arquivo: Path) -> list[dict]:
    with open(arquivo, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def conjunto_e_estratos(imagem: dict | None = None) -> tuple[dict, dict, dict]:
    """(imagem, ids por grupo, posicoes de cada estrato exclusivo dentro de ids["chuva"]).

    Estratos pela anotacao (arthur.csv), como o avaliar_tipos.py e o decompor_erros.py.
    Sem `imagem`, le o conjunto congelado direto.
    """
    if imagem is None:
        imagem = {int(l["image_id"]): l for l in ler_csv(CONJUNTOS / CONJUNTO)}
    ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in GRUPOS}
    rotulos = ler_rotulos(ANOTACAO / "arthur.csv")
    por_estrato = {e: p for e, p in estratos(rotulos, ids["chuva"]).items() if e in ESTRATOS}
    return imagem, ids, por_estrato


def bootstrap(imagem: dict, ids: dict, por_estrato: dict, cont: dict, medidas: dict, reamostras: int,
              rotulo: str = "") -> list[dict]:
    """Chuva menos controle de cada medida, no grupo e nos estratos, com ic95.

    `cont[g][chave]`: vetor por imagem (ordem de ids[g]). `medidas[nome] = (chave_num, chave_den)`.
    Devolve uma linha por (recorte, medida), com as somas originais e os intervalos.
    """
    chaves = sorted({k for _, (n, d) in medidas.items() for k in (n, d)})
    col = {k: j for j, k in enumerate(chaves)}
    matriz = {g: np.stack([np.asarray(cont[g][k], dtype=np.float64) for k in chaves], axis=1) for g in GRUPOS}
    num = np.array([col[n] for n, _ in medidas.values()])
    den = np.array([col[d] for _, d in medidas.values()])
    nomes = list(medidas)

    def razao(soma: np.ndarray) -> np.ndarray:
        d = soma[den]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(d > 0, soma[num] / d, np.nan)

    rng = np.random.default_rng(SEED)
    por_celula = {g: celulas(imagem, ids[g]) for g in GRUPOS}
    celulas_estrato = {e: {c: pos[v] for c, v in celulas(imagem, [ids["chuva"][n] for n in pos]).items()}
                       for e, pos in por_estrato.items()}
    for e, cel in celulas_estrato.items():
        for c, v in cel.items():
            if len(por_celula["controle"].get(c, ())) < len(v):
                raise SystemExit(f"{rotulo} {e}: o controle tem menos imagens que a chuva na celula {c}")

    boot = defaultdict(list)
    for _ in range(reamostras):
        for g in GRUPOS:
            pos = np.concatenate(list(reamostrar(por_celula[g], rng).values()))
            boot["grupo", g].append(razao(matriz[g][pos].sum(axis=0)))
    for _ in range(reamostras):
        for e, cel in celulas_estrato.items():
            pos = np.concatenate(list(reamostrar(cel, rng).values()))
            sorteio = np.concatenate([rng.choice(por_celula["controle"][c], size=len(v), replace=True)
                                      for c, v in cel.items()])
            boot[e, "chuva"].append(razao(matriz["chuva"][pos].sum(axis=0)))
            boot[e, "controle"].append(razao(matriz["controle"][sorteio].sum(axis=0)))

    linhas = []
    controle_inteiro = matriz["controle"].sum(axis=0)
    for recorte in ("grupo", *ESTRATOS):
        pos = np.arange(len(ids["chuva"])) if recorte == "grupo" else por_estrato[recorte]
        soma = matriz["chuva"][pos].sum(axis=0)
        v_chuva, v_controle = razao(soma), razao(controle_inteiro)
        b_chuva, b_controle = np.array(boot[recorte, "chuva"]), np.array(boot[recorte, "controle"])
        for j, nome in enumerate(nomes):
            c, k = b_chuva[:, j], b_controle[:, j]
            chuva = float(v_chuva[j])
            controle = float(v_controle[j]) if recorte == "grupo" else float(np.nanmean(k))
            linhas.append({
                "recorte": recorte, "n_imagens_chuva": len(pos), "medida": nome,
                "num_chuva": soma[num[j]], "den_chuva": soma[den[j]],
                "num_controle": controle_inteiro[num[j]] if recorte == "grupo" else "",
                "den_controle": controle_inteiro[den[j]] if recorte == "grupo" else "",
                "chuva": chuva, "chuva_ic95": ic95(c), "controle": controle, "controle_ic95": ic95(k),
                "diferenca": chuva - controle, "diferenca_ic95": ic95(c - k),
            })
    return linhas


def achatar(l: dict) -> dict:
    """Os intervalos (tupla) viram duas colunas, inf e sup; numeros arredondados."""
    saida = {}
    for k, v in l.items():
        if k.endswith("_ic95"):
            saida[f"{k}_inf"], saida[f"{k}_sup"] = v
        else:
            saida[k] = v
    return {k: (round(float(v), CASAS) if isinstance(v, (float, np.floating)) else
                int(v) if isinstance(v, np.integer) else v) for k, v in saida.items()}


def gravar_por_run(saida: Path, linhas: list[dict], run_ids: set[str]) -> None:
    """Grava `linhas` em `saida`, trocando so as linhas das runs dadas e mantendo as das outras.

    Assim rodar uma run nova atualiza a tabela da familia sem refazer as demais.
    """
    linhas = [achatar(l) for l in linhas]
    antigas = [l for l in ler_csv(saida) if l["run_id"] not in run_ids] if saida.exists() else []
    colunas = list(dict.fromkeys(k for l in linhas for k in l))
    for l in antigas:
        for k in l:
            if k not in colunas:
                colunas.append(k)
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(antigas)
        w.writerows(linhas)


def gravar_origem(saida: Path, script: str, run_ids: list[str], **campos) -> None:
    """JSON de origem ao lado da tabela. As runs de execucoes anteriores se mantem na lista."""
    arquivo = saida.with_suffix(".json")
    anteriores = json.loads(arquivo.read_text(encoding="utf-8")).get("runs", []) if arquivo.exists() else []
    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": script,
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", str(PASTA_CODIGO),
                                                        *map(str, CODIGO_RUN))),
        "runs": list(dict.fromkeys([*anteriores, *run_ids])),
        "ultimas_runs_rodadas": run_ids,
        "conjunto": CONJUNTO,
        "semente": SEED,
        "reamostragem": REAMOSTRAGEM,
        **campos,
    }
    arquivo.write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def marca(l: dict, escala: float = 100) -> str:
    inf, sup = (escala * x for x in l["diferenca_ic95"])
    return "*" if inf > 0 or sup < 0 else " "
