"""Transforma a saida do LocateAnything no 3 para 1 inteiro em run e compara chuva e controle.

O Colab (experimentos/notebooks/sondar_locateanything.py) grava so' o texto que o
modelo gerou para cada imagem. Este script:

1. confere a execucao (concluida, as imagens do pareado_completo_3para1 com o
   grupo certo, repeticao conferida igual) e le as caixas do texto com o
   ler_caixas do sondagem_locateanything.py, que recusa qualquer formato inesperado;
2. grava a run em resultados/runs/<run_id>/: manifest.json, o texto cru
   (respostas.jsonl e manifest_sondagem.json), predictions.json com score 1 em
   toda caixa e metrics.json sem mAP. Sem score por caixa nao ha curva de
   precisao e revocacao, entao nao ha mAP e a run nao entra no
   index.csv, que e' de mAP;
3. conta o destino de cada objeto da verdade com o decompor_erros.py (TIDE, IoU
   de 0,5, regras de classe do avaliar.py). Com score 1, o corte de 0,3 dos
   detectores deixa entrar toda caixa;
4. compara chuva e controle com o bootstrap do comparar_destino.py (1.000
   reamostras, semente 42), no grupo inteiro e nos estratos.

As tabelas sao de familia propria e vao para
resultados/tabelas/pareado_completo_3para1/locateanything/: erros_por_imagem.csv,
destino_objetos.csv e destino_chuva_controle.csv, com a origem no .json. O AP
do TIDE sai com toda caixa empatada em score e nao e' gravado.

    python experimentos/deteccao/converter_locateanything.py <pasta baixada do Drive>
"""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CODIGO_RUN, CONJUNTOS, REPO, RUNS, SEED, tabela  # noqa: E402
from deteccao import comparar_destino, decompor_erros  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, base_da_run, git, sha256  # noqa: E402
from deteccao.avaliar_tipos import ler_rotulos  # noqa: E402
from deteccao.sondagem_locateanything import ler_caixas  # noqa: E402

CONJUNTO = "pareado_completo_3para1.csv"
PACOTE = "locate_pareado_completo_3para1"
FAMILIA = "locateanything"
ANOTADOR = "arthur"
REAMOSTRAS = 1000


def ler_execucao(baixada: Path) -> tuple[dict, list[dict]]:
    """Manifest e respostas da execucao do Colab, conferidos contra o conjunto."""
    m = json.loads((baixada / "manifest_sondagem.json").read_text(encoding="utf-8"))
    if m["status"] != "concluida" or m["limite_teste"] or m["pacote"] != PACOTE:
        raise SystemExit(f"execucao incompleta ou de outro pacote: {m['status']}, {m['pacote']}")
    if m["n_respondidas"] != m["n_imagens"] or not m["repeticoes_todas_iguais"]:
        raise SystemExit("faltam imagens ou a repeticao deu texto diferente")
    with open(baixada / "respostas.jsonl", encoding="utf-8") as f:
        respostas = [json.loads(l) for l in f if l.strip()]
    with open(CONJUNTOS / CONJUNTO, encoding="utf-8") as f:
        conjunto = {int(l["image_id"]): l for l in csv.DictReader(f)}
    if len(respostas) != len(conjunto) or {r["image_id"] for r in respostas} != set(conjunto):
        raise SystemExit(f"as imagens respondidas nao sao as de {CONJUNTO}")
    for r in respostas:
        l = conjunto[r["image_id"]]
        if r["file_name"] != l["file_name"] or r["grupo"] != l["grupo"]:
            raise SystemExit(f"imagem {r['image_id']}: nome ou grupo diferente do conjunto")
    return m, respostas


def gravar_run(baixada: Path, m: dict, respostas: list[dict]) -> Path:
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    if alterado:
        raise SystemExit("codigo da deteccao com alteracao nao comitada: o numero de uma run tem que ser reproduzivel")
    run_id = f"{m['sondagem_id'][:13]}-{FAMILIA}-{Path(CONJUNTO).stem}-baseline"
    pasta = RUNS / run_id
    pasta.mkdir(exist_ok=False)
    for nome in ("manifest_sondagem.json", "respostas.jsonl"):
        shutil.copy(baixada / nome, pasta / nome)

    predicoes, sem_area = [], 0
    for r in respostas:
        for c, x, y, w, h in ler_caixas(r["respostas"][0], r["largura"], r["altura"], m["classes"]):
            if w > 0 and h > 0:
                predicoes.append({"image_id": r["image_id"], "category_id": c,
                                  "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], "score": 1.0})
            else:
                sem_area += 1
    (pasta / "predictions.json").write_text(json.dumps(predicoes), encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "data": m["data"],
        "status": "concluida",
        "smoke_test": False,
        "detector": FAMILIA,
        "checkpoint": f"{m['modelo']}@{m['revisao']}",
        "checkpoint_treino": "NVIDIA (LocateAnything-3B, como publicado, sem fine-tune)",
        "mapeamento_classes": ("texto: o prompt pede as 8 classes da avaliacao com os nomes do COCO; "
                               "cada caixa recebe o id COCO da classe e o mapeamento para o BDD100K e' "
                               "aplicado na avaliacao, como nos detectores"),
        "preprocessamento": "nenhum",
        "dataset": "BDD100K",
        "split": "val",
        "subconjunto": CONJUNTO,
        "subconjunto_sha256": sha256(CONJUNTOS / CONJUNTO),
        "n_imagens": len(respostas),
        "estrato": "nenhum: a inferencia cobre o conjunto inteiro, os estratos saem na avaliacao",
        "seed": SEED,
        "configuracao": {
            "prompt": m["prompt"], "classes": m["classes"], "geracao": m["geracao"], "dtype": m["dtype"],
            "atencao": m["atencao"],
            "score": "nenhum: o modelo nao da' score por caixa; toda caixa entra com score 1",
            "coordenadas": "0 a 1000 na largura e na altura da imagem, convertidas para pixels",
            "semente": "nao usada: temperatura 0, geracao gulosa",
        },
        "execucao_colab": {"sondagem_id": m["sondagem_id"], "script_sha256": m["script_sha256"],
                           "pacote_sha256": m["pacote_sha256"], "zip_sha256": m["zip_sha256"],
                           "repeticoes_conferidas": m["repeticoes_conferidas"],
                           "memoria_gpu_pico_gb": m["memoria_gpu_pico_gb"]},
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "commit_vendor": {},
        "bibliotecas": {"python": m["python"], **m["bibliotecas"]},
        "hardware": f"{m['gpu']} no Colab, {m['cpus']} CPUs",
        "carga_modelo_s": m["carga_modelo_s"],
        "duracao_s": m["segundos_geracao_total"],
        "n_predicoes": len(predicoes),
        "caixas_sem_area_descartadas": sem_area,
    }
    (pasta / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    b, regras = base_da_run(manifest)
    metricas = {
        "run_id": run_id,
        "avaliado_em": datetime.now().isoformat(timespec="seconds"),
        "smoke_test": False,
        "avaliacao": {"script": Path(__file__).resolve().relative_to(REPO).as_posix(),
                      "commit_codigo": git("rev-parse", "HEAD"), "codigo_com_alteracoes_nao_comitadas": alterado,
                      "verdade": b["verdade"].name, "verdade_sha256": sha256(b["verdade"]),
                      "mapeamento_classes": regras["descricao"],
                      "classes_avaliadas": sorted(set(regras["para"].values()))},
        "mAP": None,
        "nota": ("sem score por caixa: sem mAP. A medida e' o destino dos objetos da verdade, em "
                 f"resultados/tabelas/{Path(CONJUNTO).stem}/{FAMILIA}/destino_chuva_controle.csv"),
        "recortes": {},
    }
    (pasta / "metrics.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return pasta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("baixada", type=Path, help="pasta da execucao baixada do Drive (tcc_finetune/sondagens/<nome>)")
    args = p.parse_args()

    m, respostas = ler_execucao(args.baixada)
    pasta = gravar_run(args.baixada, m, respostas)
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]

    rotulos = ler_rotulos(ANOTACAO / f"{ANOTADOR}.csv")
    _, destinos, imagens = decompor_erros.avaliar_run(pasta, rotulos)
    saida = tabela("destino_chuva_controle.csv", CONJUNTO, FAMILIA)
    decompor_erros.gravar(imagens, saida.with_name("erros_por_imagem.csv"))
    decompor_erros.gravar(destinos, saida.with_name("destino_objetos.csv"))

    imagem = {int(l["image_id"]): l for l in comparar_destino.ler(CONJUNTOS / CONJUNTO)}
    por_id = {int(l["image_id"]): l for l in comparar_destino.ler(saida.with_name("erros_por_imagem.csv"))}
    linhas = [{"detector": FAMILIA, "preprocessamento": "nenhum", **l}
              for l in comparar_destino.comparar_run(run_id, por_id, imagem, REAMOSTRAS)]
    comparar_destino.conferir(linhas, comparar_destino.ler(saida.with_name("destino_objetos.csv")))
    comparar_destino.gravar(linhas, saida)

    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).resolve().relative_to(REPO).as_posix(),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "runs": [run_id],
        "anotacao": f"{ANOTADOR}.csv",
        "subconjunto": CONJUNTO,
        "saidas": ["erros_por_imagem.csv", "destino_objetos.csv", saida.name],
        "limiar_score": f"nenhum: toda caixa tem score 1, entao o corte de {LIMIAR_DESCARTE} dos detectores deixa "
                        "entrar todas",
        "iou_positivo": decompor_erros.IOU_POSITIVO, "iou_fundo": decompor_erros.IOU_FUNDO,
        "reamostras": REAMOSTRAS,
        "semente": SEED,
        "reamostragem": comparar_destino.REAMOSTRAGEM,
        "unidades": comparar_destino.UNIDADES,
        "nota": "o AP do TIDE, com toda caixa empatada em score, nao e' gravado",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{run_id}: {manifest['n_predicoes']} caixas em {manifest['n_imagens']} imagens, "
          f"{manifest['caixas_sem_area_descartadas']} sem area descartadas")
    comparar_destino.imprimir(linhas)
    print(saida.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
