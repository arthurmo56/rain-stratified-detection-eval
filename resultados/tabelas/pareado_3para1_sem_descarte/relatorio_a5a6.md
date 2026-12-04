# Análises A5 e A6 (23/11/2026)

Conjunto `pareado_3para1_sem_descarte`: 625 imagens de chuva e 1.875 de controle. Estratos exclusivos
pela `resultados/anotacao/arthur.csv` (sem_tipo 201, só névoa 56, só gota 308, combinação 60; só rastro
tem 0). Bootstrap: 1.000 reamostras, semente 42, mesma ordem de sorteios do `comparar_destino.py`.
Diferença = chuva menos controle. `*` = ic95 da diferença fora do zero. Sem inferência nova, sem
alterar `comparar_grupos.py` nem `comparar_destino.py`. Código em `experimentos/analise/` (fora de
`CODIGO_RUN`, para não travar o `avaliar.py` das runs novas).

Runs (as mesmas das tabelas atuais, sem PReNet):
- COCO, raiz: `20261028-0937-yolo11n-...-baseline`, `20261028-0944-efficientdet-...-baseline`,
  `20261028-0956-fasterrcnn-...-baseline`
- ajustes finos: `20261108-0949-yolo11n-finetune-...-baseline`, `20261115-1824-efficientdet-finetune-...-baseline`,
  `20261115-1824-fasterrcnn-finetune-...-baseline`
- `20261119-1655-locateanything-pareado_completo_3para1-baseline`

## Arquivos

Em `resultados/tabelas/pareado_3para1_sem_descarte/` (raiz = COCO; subpastas `20261107-2321-yolo11n-treino_claro`,
`20261114-2341-efficientdet-treino_claro`, `20261114-2341-fasterrcnn-treino_claro`, `locateanything`):
- `composicao_objetos.csv` (A5a, só na raiz, não depende de modelo);
- `cobertura_nao_ocluidos.csv` (A5b, raiz e subpastas);
- `erros_chuva_controle.csv` e `erros_dap_descritivo.csv` (A6, raiz e subpastas; LocateAnything só o primeiro);
- cada um com `.json` de origem ao lado.

## Provas de reprodução

- A5a: a contagem dos objetos por tamanho bate com `composicao_tamanho_pareado.csv` (chuva 9.042 =
  4.385 + 3.081 + 1.576; controle 28.475 = 14.635 + 9.679 + 4.161). Os objetos, ocluídos e truncados
  contados nos JSON do Scalabel (`../100k_labels/100k/val/`) batem com os do arquivo COCO, que é a fonte
  do `avaliar.py` (`montar_verdade`, rider ignorado, traffic sign fora). A faixa de tamanho usa o campo
  `area` do COCO, como o `comparar_grupos.py`; a área w x h da caixa move 1 objeto do controle entre
  médio e grande (por isso o `cobertura_nao_ocluidos` usa w x h, como o `comparar_precisao.py`).
- A5b: com a verdade inteira, as sete runs reproduzem o `precisao_chuva_controle.csv`: contagens de
  achados e de objetos iguais, e cobertura, intervalos e diferença dentro de 6e-5 (5e-4 no
  LocateAnything, score empatado), em todos os recortes e faixas. O script para se não bater.
- A6: o Miss por imagem soma o `sem_caixa` do `erros_por_imagem.csv` e o `fora_no_fundo` soma o
  `caixas_no_fundo_sem_equivalente`, nas sete runs. Com todas as caixas, as contagens de Cls, Loc, Dupe,
  Bkg e Miss na chuva batem com as `n_*` do `erros_tide.csv` nas seis runs que o têm.

## A5a: chuva contra controle, só rótulos (`composicao_objetos.csv`)

Grupo (625 contra 1.875 imagens):
- ocluídos: 51,3% contra 54,8%, diferença -3,6 pontos [-5,3; -1,8] *. A chuva tem menos, não mais;
- truncados: 9,2% contra 7,7%, +1,5 [+0,8; +2,2] *;
- objetos por imagem: 14,5 contra 15,2, -0,7 [-1,4; -0,1] *;
- tamanho: pequenos 48,5% contra 51,4% (-2,9 [-4,7; -1,1] *), médios sem diferença, grandes 17,4%
  contra 14,6% (+2,8 [+1,6; +4,1] *);
- classes: car 65,6% contra 69,2% (-3,6 *), traffic light 21,3% contra 18,1% (+3,3 *), truck 3,8%
  contra 2,8% (+1,0 *), bike 0,3% contra 0,6% (-0,3 *); person, bus, motor sem diferença.

Estratos: só gota repete o padrão do grupo (ocluídos -4,2 *, truncados +2,2 *, grandes +3,7 *,
pequenos -4,6 *, car -4,5 *, traffic light +3,5 *). Sem tipo, só névoa e combinação têm ic95 que
cruza o zero em oclusão e truncamento (60 e 56 imagens dão intervalo largo). Conclusão: o pareamento
por cena e período não iguala oclusão, truncamento, tamanho nem classe. A diferença existe, mas a
oclusão aponta no sentido que deixaria a chuva mais fácil, não mais difícil.

## A5b: cobertura sem os ocluídos (`cobertura_nao_ocluidos.csv`)

Médios e grandes, grupo inteiro, diferença chuva menos controle × 100 (verdade inteira / não ocluídos /
não ocluídos e não truncados):

| Modelo | inteira | não ocluídos | não ocl. e não trunc. |
|---|---|---|---|
| YOLO11n COCO | -3,4 * | -5,5 * | -7,4 * |
| EfficientDet-D0 COCO | -0,8 | -2,2 | -3,0 |
| Faster R-CNN COCO | -5,0 * | -5,0 * | -6,9 * |
| YOLO11n fine-tune | -5,1 * | -3,8 * | -4,1 * |
| EfficientDet-D0 fine-tune | -3,1 * | -3,0 * | -4,2 * |
| Faster R-CNN fine-tune | -3,1 * | -2,8 * | -3,1 * |
| LocateAnything | -2,5 * | -2,0 * | -2,6 * |

A queda se mantém: os seis modelos com queda fora do acaso na verdade inteira continuam fora do acaso
nas duas versões, e o EfficientDet-D0 COCO continua dentro do acaso nas três. Nos três modelos COCO a
queda cresce sem os ocluídos (a chuva tem menos ocluídos, que são os mais difíceis); nos ajustes finos
e no LocateAnything ela encolhe de 0,1 a 1,3 ponto, sem sair do `*`.

Por estrato (médios e grandes, verdade inteira / não ocluídos): só gota segue fora do acaso em seis
modelos nas duas versões (YOLO11n COCO -5,0 / -8,5; Faster R-CNN COCO -6,8 / -7,9; YOLO11n fine-tune
-6,5 / -6,0; EfficientDet-D0 fine-tune -4,1 / -5,7; Faster R-CNN fine-tune -4,9 / -5,0; LocateAnything
-3,3 / -3,8; o EfficientDet-D0 COCO fica dentro do acaso). No só névoa, a queda da verdade inteira
(-1,0 a -5,5, nenhuma fora do acaso nesta tabela) vira positiva em quatro modelos sem os ocluídos
(Faster R-CNN COCO +0,4, EfficientDet-D0 fine-tune +2,7, Faster R-CNN fine-tune +0,7, LocateAnything
+2,4), com 56 imagens e intervalo largo: não dá para dizer que a queda no só névoa é só oclusão, nem o
contrário. Resultado para o texto qualquer que seja o sentido.

## A6: erros por imagem, chuva menos controle (`erros_chuva_controle.csv`)

Normalização: por imagem, para todos os tipos. A imagem é a unidade do bootstrap e o denominador não
depende do detector. Ressalva: a chuva tem 0,7 objeto a menos por imagem (A5a), então o Miss por imagem
mistura o que o detector perde com quantos objetos há; a coluna `objetos_verdade` dá a escala e a
fração de objetos sem caixa está em `destino_chuva_controle.csv`. Miss, Bkg, Cls, Loc e Dupe são
as contagens de caixas ou objetos do TIDE (IoU 0,5, fundo 0,1) com score a partir de 0,3 (LocateAnything,
todas). `fora_da_avaliacao` é caixa de classe sem equivalente nas oito (score a partir de 0,3).

Grupo, diferença em erros por imagem (`*` = ic95 fora do zero):

| Modelo | Miss | Bkg | Cls | Loc | Dupe | fora da avaliação |
|---|---|---|---|---|---|---|
| YOLO11n COCO | -0,50 | -0,01 | +0,01 | +0,07 | +0,01 | +0,046 * |
| EfficientDet-D0 COCO | -0,69 * | +0,01 | +0,08 * | +0,05 | 0,00 | +0,010 |
| Faster R-CNN COCO | +0,32 | +0,54 * | +0,04 | -0,32 | -0,12 * | -0,019 |
| YOLO11n fine-tune | +0,25 | +0,11 * | +0,02 | -0,16 * | -0,13 * | 0 |
| EfficientDet-D0 fine-tune | 0,00 | -0,02 | +0,05 | -0,36 * | -0,01 | 0 |
| Faster R-CNN fine-tune | +0,26 * | +0,27 | 0,00 | -0,16 | -0,13 * | 0 |
| LocateAnything | +0,04 | +0,21 | +0,01 | -0,01 | +0,01 | 0 |

(Os ajustes finos e o LocateAnything têm só as oito classes: fora da avaliação é zero por construção.)

Leitura:
- O erro de caixa que mais cresce na chuva é a caixa no fundo (Bkg), mas só em dois modelos fora do
  acaso: Faster R-CNN COCO (+0,54 por imagem) e YOLO11n fine-tune (+0,11). Faster R-CNN fine-tune
  (+0,27) e LocateAnything (+0,21) têm sinal positivo dentro do acaso. Cls não cresce em nenhum de forma
  consistente (só EfficientDet-D0 COCO, +0,08). Dupe e Loc caem na chuva em vários modelos: menos
  caixas sobrepostas, coerente com menos objetos achados.
- Objeto perdido (Miss) cresce fora do acaso só no Faster R-CNN fine-tune (+0,26); no EfficientDet-D0
  COCO ele cai (-0,69), efeito de a chuva ter menos objetos por imagem. Miss por imagem não é boa
  medida da perda aqui, pela ressalva acima.
- Só gota (308 imagens): Bkg +0,57 * no Faster R-CNN COCO, +0,12 no YOLO11n fine-tune (dentro do
  acaso), +0,34 no Faster R-CNN fine-tune (dentro do acaso); Miss +0,50 * no Faster R-CNN fine-tune.
  Caixa de classe fora da avaliação +0,069 * no YOLO11n COCO; no Faster R-CNN COCO +0,086 (dentro do
  acaso), das quais bird +0,095 sem `*`. Ou seja: a caixa no fundo e a caixa de classe fora da
  avaliação crescem na gota em alguns modelos, mas não há padrão que atravesse os sete. Só névoa (56) e
  combinação (60) quase não dão nada fora do acaso (combinação: Cls +0,33 * no EfficientDet-D0
  fine-tune; fora da avaliação -0,37 * no Faster R-CNN COCO).
- Hipótese a levantar, sem escolher: o Bkg crescente aparece em quatro modelos com sinal positivo
  (dois fora do acaso). Vale conferir se depende do corte de 0,3 (A2) antes de ligar a gota ao falso
  positivo.

## dAP do TIDE, descritivo (`erros_dap_descritivo.csv`)

Grupo, chuva menos controle, × 100, sem intervalo, com todas as caixas da run. Descritivo.

| Modelo | dAP Cls | Loc | Both | Dupe | Bkg | Miss | FalsePos | FalseNeg | AP50 TIDE |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11n COCO | +0,1 | +0,9 | -0,4 | -0,1 | 0,0 | 0,0 | -3,5 | +4,2 | +1,4 |
| EfficientDet-D0 COCO | +0,9 | -0,5 | 0,0 | 0,0 | +0,2 | +0,1 | +1,6 | -1,9 | +2,6 |
| Faster R-CNN COCO | -1,0 | -0,7 | +0,2 | 0,0 | +1,1 | +1,1 | +1,4 | -0,7 | -1,7 |
| YOLO11n fine-tune | -0,3 | +0,8 | -0,1 | -0,1 | +1,1 | +6,8 | -1,2 | +10,8 | -0,7 |
| EfficientDet-D0 fine-tune | -2,1 | -0,2 | +0,6 | 0,0 | +0,2 | +1,2 | -0,5 | +0,6 | +1,4 |
| Faster R-CNN fine-tune | -1,6 | -1,9 | -0,3 | -0,1 | +0,2 | +9,6 | -4,6 | +11,7 | -8,4 |

Sinais a levantar: o AP50 do TIDE na chuva fica acima do controle no YOLO11n COCO e nos dois
EfficientDet-D0 (+1,4, +2,6, +1,4), o que contraria a expectativa de queda. É o AP50 do conjunto de
625 contra 1.875 imagens, sem intervalo; o intervalo está no `chuva_controle.csv`. Não foi investigado
aqui.

## Scripts e como rodar só uma run nova

Todos recebem `run_id` e gravam na pasta da família da run (`familia()`): uma run de ajuste fino com
`treino` novo cai numa subpasta nova, sem tocar nas demais. Na raiz (COCO), rodar um `run_id` troca só as
linhas dele. Pré-requisito: o `decompor_erros.py` e o `comparar_precisao.py` dessa run já rodados
(o A5b confere a cobertura contra o `precisao_chuva_controle.csv`; o A6 confere contra o
`erros_por_imagem.csv`).

```
python experimentos/analise/cobertura_nao_ocluidos.py <run_id>
python experimentos/analise/erros_chuva_controle.py <run_id>
python experimentos/analise/composicao_objetos.py          # só rótulos, uma vez
```

Tempo: segundos a poucos minutos por run (medido: YOLO11n COCO, 6 s no A5b e 26 s no A6), um modelo por vez, memória baixa.
Para a run nova do EfficientDet-D0 com ajuste fino, rodar os dois com o `run_id` dela.

Código: `experimentos/analise/pareado_boot.py` (bootstrap comum e gravação por run),
`composicao_objetos.py`, `cobertura_nao_ocluidos.py`, `erros_chuva_controle.py`. Não comitado.
