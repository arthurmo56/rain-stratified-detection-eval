"""LocateAnything num pacote de imagens do val (dados/pacote_sondagem.py). Roda no Colab, numa L4.

Serve a sondagem das 24 folhas dos casos extremos e a comparacao no
pareado_completo_3para1 inteiro. Nao e' run de detector: o modelo nao
da' score por caixa, entao nao ha mAP. Este script so grava, para cada imagem, o
texto que o modelo gerou, sem interpretar. A leitura das caixas e a contagem
contra a verdade sao feitas depois, fora do Colab, onde o formato pode ser
conferido contra o texto: experimentos/deteccao/sondagem_locateanything.py nas
24 folhas e experimentos/deteccao/converter_locateanything.py no conjunto inteiro.

Configuracao fixada antes de rodar, sem fine-tune:
- modelo nvidia/LocateAnything-3B no commit REVISAO, em BF16, carregado com o
  codigo do proprio repositorio (trust_remote_code), como no exemplo do model card;
- o prompt de deteccao do card, com as 8 classes da avaliacao nos nomes
  do COCO, separadas por </c>;
- geracao "hybrid" e ate 8.192 tokens novos, como o card sugere. Temperatura 0,
  que no codigo do modelo (generate_utils.sample_tokens) escolhe sempre o token
  mais provavel, no lugar dos 0,7 com sorteio do exemplo. top_p e
  repetition_penalty ficam os do exemplo;
- cada imagem roda uma vez; as N primeiras (--repetir) rodam duas, para conferir
  que o texto sai igual. A sondagem de 15/11 rodou as 24 folhas duas vezes.

Sem o MagiAttention (so' Hopper e Blackwell), o modelo cai sozinho para a
atencao SDPA do PyTorch (modeling_qwen2.Qwen2DecoderLayer), que o card chama de
mais lenta e igual no resultado.

Saida, numa subpasta de --saida com o nome da execucao:
- respostas.jsonl: uma linha por imagem, gravada assim que a imagem termina;
- manifest_sondagem.json.
Se o Colab cair no meio, rodar de novo com --continuar <nome da execucao> pula
as imagens que ja estao no respostas.jsonl e segue na mesma pasta.

    python sondar_locateanything.py --imagens /content/locate_pareado_completo_3para1 \\
        --lista locate_pareado_completo_3para1.json --saida <pasta>
    python sondar_locateanything.py ... --continuar 20261119-2100-locateanything-pareado_completo_3para1
    python sondar_locateanything.py --imagens /content/sondagem_casos --lista sondagem_casos.json \\
        --saida <pasta> --repetir 24    (as 24 folhas, como em 15/11)
"""

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image

MODELO = "nvidia/LocateAnything-3B"
REVISAO = "c32291ca5e996f5a7a485845b4f57a233936bba0"  # commit do repositorio no Hugging Face em 15/11/2026
CLASSES = ["person", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light"]
PROMPT = "Locate all the instances that matches the following description: " + "</c>".join(CLASSES) + "."
GERACAO = {"generation_mode": "hybrid", "max_new_tokens": 8192, "temperature": 0.0, "top_p": 0.9,
           "repetition_penalty": 1.1, "use_cache": True}
BRASILIA = timezone(timedelta(hours=-3))


def sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


class LocateAnything:
    """O LocateAnythingWorker do model card, so' com a geracao de GERACAO."""

    def __init__(self):
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODELO, revision=REVISAO, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(MODELO, revision=REVISAO, trust_remote_code=True)
        self.modelo = AutoModel.from_pretrained(MODELO, revision=REVISAO, torch_dtype=torch.bfloat16,
                                                trust_remote_code=True).to("cuda").eval()

    @torch.no_grad()
    def responder(self, imagem: Image.Image) -> str:
        mensagens = [{"role": "user", "content": [{"type": "image", "image": imagem},
                                                  {"type": "text", "text": PROMPT}]}]
        texto = self.processor.py_apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)
        imagens, videos = self.processor.process_vision_info(mensagens)
        entrada = self.processor(text=[texto], images=imagens, videos=videos, return_tensors="pt").to("cuda")
        saida = self.modelo.generate(
            pixel_values=entrada["pixel_values"].to(torch.bfloat16),
            input_ids=entrada["input_ids"],
            attention_mask=entrada["attention_mask"],
            image_grid_hws=entrada.get("image_grid_hws", None),
            tokenizer=self.tokenizer,
            verbose=False,
            **GERACAO,
        )
        if isinstance(saida, tuple):
            saida = saida[0]
        return saida[0] if isinstance(saida, list) else saida


def ja_feitas(arquivo: Path) -> list[dict]:
    """Linhas completas do respostas.jsonl. Uma ultima linha cortada pela queda do Colab e' descartada."""
    if not arquivo.exists():
        return []
    linhas = []
    for texto in arquivo.read_text(encoding="utf-8").splitlines():
        try:
            linhas.append(json.loads(texto))
        except json.JSONDecodeError:
            break
    arquivo.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas), encoding="utf-8")
    return linhas


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--imagens", type=Path, required=True, help="pasta com as imagens extraidas do zip")
    p.add_argument("--lista", type=Path, required=True, help="o .json do pacote")
    p.add_argument("--saida", type=Path, required=True, help="pasta no Drive onde cada execucao ganha uma subpasta")
    p.add_argument("--repetir", type=int, default=10, help="as N primeiras imagens rodam duas vezes")
    p.add_argument("--continuar", default=None, help="nome de uma execucao que parou no meio")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens: teste")
    args = p.parse_args()

    pacote = json.loads(args.lista.read_text(encoding="utf-8"))
    nome = pacote.get("nome", "casos_extremos")
    lista = pacote["imagens"][:args.limite]
    for item in lista:
        if sha256(args.imagens / item["file_name"]) != item["sha256"]:
            raise SystemExit(f"{item['file_name']} difere da imagem do pacote")

    agora = datetime.now(BRASILIA)
    if args.continuar:
        pasta = args.saida / args.continuar
        manifest = json.loads((pasta / "manifest_sondagem.json").read_text(encoding="utf-8"))
        configuracao = {"pacote_sha256": sha256(args.lista), "revisao": REVISAO, "prompt": PROMPT,
                        "geracao": GERACAO, "repetir_primeiras": args.repetir, "limite_teste": args.limite}
        for chave, valor in configuracao.items():
            if manifest[chave] != valor:
                raise SystemExit(f"{chave} diferente da execucao {args.continuar}: comece uma execucao nova")
        manifest["retomadas"] = manifest.get("retomadas", []) + [agora.isoformat(timespec="seconds")]
    else:
        sondagem_id = f"{agora:%Y%m%d-%H%M}-locateanything-{nome}" + ("-teste" if args.limite else "")
        pasta = args.saida / sondagem_id
        pasta.mkdir(parents=True, exist_ok=False)
        manifest = None
    arquivo = pasta / "respostas.jsonl"
    feitas = ja_feitas(arquivo)
    nomes_feitos = {r["file_name"] for r in feitas}
    print(pasta.name, f"({len(feitas)} imagens ja feitas)" if feitas else "", flush=True)

    t0 = time.perf_counter()
    modelo = LocateAnything()
    carga_s = time.perf_counter() - t0
    atencao = getattr(getattr(modelo.modelo.config, "text_config", None), "_attn_implementation", "nao informada")
    print(f"modelo carregado em {carga_s:.0f} s; atencao: {atencao}", flush=True)

    if manifest is None:
        manifest = {
            "sondagem_id": pasta.name,
            "data": agora.isoformat(timespec="seconds"),
            "status": "em_execucao",
            "modelo": MODELO,
            "revisao": REVISAO,
            "dtype": "bfloat16",
            "atencao": atencao,
            "prompt": PROMPT,
            "classes": CLASSES,
            "geracao": GERACAO,
            "repetir_primeiras": args.repetir,
            "pacote": nome,
            "pacote_sha256": sha256(args.lista),
            "zip_sha256": pacote["pacote"]["sha256"],
            "n_imagens": len(lista),
            "limite_teste": args.limite,
            "script_sha256": sha256(Path(__file__)),
            "python": platform.python_version(),
            "bibliotecas": {b: version(b) for b in ("torch", "transformers", "torchvision", "pillow", "numpy",
                                                    "peft")},
            "gpu": torch.cuda.get_device_name(0),
            "cpus": os.cpu_count(),
            "carga_modelo_s": round(carga_s, 1),
            "nota": "Texto cru do modelo, sem interpretar. Sem score por caixa: nao ha mAP.",
        }
    elif manifest["script_sha256"] != sha256(Path(__file__)):
        raise SystemExit("o script mudou desde o inicio da execucao: comece uma execucao nova")

    def gravar_manifest(**extra) -> None:
        manifest.update(extra)
        (pasta / "manifest_sondagem.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")

    gravar_manifest(status="em_execucao")
    pendentes = [(k, item) for k, item in enumerate(lista, 1) if item["file_name"] not in nomes_feitos]
    t_sessao = time.perf_counter()
    with open(arquivo, "a", encoding="utf-8") as f:
        for n, (k, item) in enumerate(pendentes, 1):
            imagem = Image.open(args.imagens / item["file_name"]).convert("RGB")
            textos, segundos = [], []
            for _ in range(2 if k <= args.repetir else 1):
                t = time.perf_counter()
                textos.append(modelo.responder(imagem))
                torch.cuda.synchronize()
                segundos.append(round(time.perf_counter() - t, 2))
            linha = {**{c: v for c, v in item.items() if c != "sha256"}, "largura": imagem.width,
                     "altura": imagem.height, "respostas": textos, "segundos": segundos,
                     "iguais": len(set(textos)) == 1 if len(textos) > 1 else None}
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if k <= max(args.repetir, 3) or n % 50 == 0 or n == len(pendentes):
                falta_min = (time.perf_counter() - t_sessao) / n * (len(pendentes) - n) / 60
                iguais = "" if linha["iguais"] is None else f", repeticoes iguais: {linha['iguais']}"
                print(f"{k}/{len(lista)} {item['file_name']}: {textos[0].count('<box>')} caixas, "
                      f"{' e '.join(f'{s:.1f}' for s in segundos)} s{iguais}; faltam uns {falta_min:.0f} min",
                      flush=True)
            if k == 1:
                print(f">>> texto da primeira imagem:\n{textos[0][:1500]}\n", flush=True)

    respostas = ja_feitas(arquivo)
    repetidas = [r for r in respostas if r["iguais"] is not None]
    completa = len(respostas) == len(lista)
    gravar_manifest(status="concluida" if completa else "incompleta",
                    n_respondidas=len(respostas),
                    segundos_geracao_total=round(sum(sum(r["segundos"]) for r in respostas), 1),
                    repeticoes_conferidas=len(repetidas),
                    repeticoes_todas_iguais=all(r["iguais"] for r in repetidas),
                    memoria_gpu_pico_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"\n=== fim: {len(respostas)} de {len(lista)} imagens, repeticoes iguais em "
          f"{sum(r['iguais'] for r in repetidas)} de {len(repetidas)}, pico de memoria "
          f"{manifest['memoria_gpu_pico_gb']} GB", flush=True)
    print(f"saida: {pasta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
