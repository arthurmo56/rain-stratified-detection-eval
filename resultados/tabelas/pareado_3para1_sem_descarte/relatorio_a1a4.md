# Relatorio das analises A1 a A4

Gerado a partir das tabelas em `resultados/tabelas/pareado_3para1_sem_descarte/` (conjunto `pareado_3para1_sem_descarte`, 625 imagens de chuva e 1.875 de controle), 1.000 reamostras, semente 42. Diferencas em pontos percentuais (x100). `*` = intervalo de 95% fora do zero. Nada aqui e' numero de memoria: cada secao cita a tabela.

## Prova de reproducao (corte 0,3, 1.000 reamostras, semente 42)

Tabela de referencia: `precisao_chuva_controle.csv`. O `precisao_cortes.py` reproduz, a cada execucao, grupo e estratos (cobertura, precisao, F1; todos, pequeno, medio_grande; chuva, controle, diferenca e intervalos; contagens), e aborta se a diferenca passar de 5e-5 (a tabela antiga tem 4 casas). O `cobertura_por_corte.py` repete a prova no grupo.

| modelo | valores comparados (A2) | maior diferenca (A2) | valores (A3c) | maior diferenca (A3c) | fonte |
|---|---|---|---|---|---|
| YOLO11n COCO | 540 | 5.0e-05 | 26 | 5.0e-05 | `precisao_cortes.csv` |
| EfficientDet-D0 COCO | 540 | 5.0e-05 | 26 | 5.0e-05 | `precisao_cortes.csv` |
| Faster R-CNN COCO | 540 | 5.0e-05 | 26 | 4.9e-05 | `precisao_cortes.csv` |
| YOLO11n ajuste fino | 540 | 5.0e-05 | 26 | 4.9e-05 | `20261107-2321-yolo11n-treino_claro/precisao_cortes.csv` |
| EfficientDet-D0 ajuste fino | 540 | 5.0e-05 | 26 | 5.0e-05 | `20261114-2341-efficientdet-treino_claro/precisao_cortes.csv` |
| Faster R-CNN ajuste fino | 540 | 5.0e-05 | 26 | 4.8e-05 | `20261114-2341-fasterrcnn-treino_claro/precisao_cortes.csv` |
| LocateAnything | 540 | 5.0e-05 | sem score | - | `locateanything/precisao_cortes.csv` |

Resultado: reproduz nos sete modelos. A maior diferenca (menos de 5e-5) e' o arredondamento da tabela antiga.

## A1, diferenca entre estratos (`interacao_estratos.csv`)

Contraste: (estrato menos o controle dele) menos (sem tipo menos o controle dele), corte 0,3 (LocateAnything: todas as caixas). Sem tipo: 201 imagens; so gota: 308; so nevoa: 56; combinacao: 60.

### so_gota contra sem_tipo, medios e grandes

| modelo | cobertura | p | precisao | p | F1 | p |
|---|---|---|---|---|---|---|
| YOLO11n COCO | -4.2 [-9.6; +1.1] | 0.144 | -2.1 [-6.7; +2.8] | 0.356 | -3.7 [-8.3; +0.8] | 0.122 |
| EfficientDet-D0 COCO | -3.5 [-8.4; +1.8] | 0.186 | -1.7 [-7.3; +3.6] | 0.556 | -3.1 [-7.8; +1.6] | 0.210 |
| Faster R-CNN COCO | -3.5 [-8.6; +1.8] | 0.216 | -2.0 [-6.2; +2.2] | 0.396 | -2.5 [-6.5; +1.5] | 0.242 |
| YOLO11n ajuste fino | -3.4 [-8.2; +1.4] | 0.180 | +1.0 [-2.6; +4.8] | 0.614 | -1.5 [-5.0; +2.1] | 0.418 |
| EfficientDet-D0 ajuste fino | -2.2 [-7.0; +2.7] | 0.388 | -3.9 [-8.1; +0.7] | 0.088 | -2.9 [-7.0; +1.2] | 0.152 |
| Faster R-CNN ajuste fino | -4.0* [-7.9; -0.1] | 0.036 | -2.9 [-7.3; +1.8] | 0.222 | -3.4 [-6.8; +0.2] | 0.076 |
| LocateAnything | -1.5 [-6.0; +3.2] | 0.524 | -1.8 [-6.1; +2.5] | 0.470 | -1.7 [-5.5; +2.3] | 0.424 |

### so_nevoa contra sem_tipo, medios e grandes

| modelo | cobertura | p | precisao | p | F1 | p |
|---|---|---|---|---|---|---|
| YOLO11n COCO | -2.2 [-10.9; +6.8] | 0.622 | +0.1 [-7.2; +7.6] | 0.978 | -1.4 [-7.7; +5.5] | 0.690 |
| EfficientDet-D0 COCO | -2.4 [-10.1; +5.7] | 0.594 | -2.2 [-10.8; +6.4] | 0.632 | -2.5 [-9.4; +4.9] | 0.526 |
| Faster R-CNN COCO | +1.2 [-5.5; +8.2] | 0.736 | +1.8 [-4.5; +8.2] | 0.574 | +1.7 [-3.7; +7.4] | 0.536 |
| YOLO11n ajuste fino | -2.4 [-9.5; +5.4] | 0.546 | -1.3 [-7.1; +5.0] | 0.648 | -1.9 [-6.9; +3.4] | 0.450 |
| EfficientDet-D0 ajuste fino | -0.2 [-7.6; +7.3] | 0.984 | +0.3 [-7.0; +7.7] | 0.940 | +0.0 [-5.9; +6.2] | 0.986 |
| Faster R-CNN ajuste fino | -0.2 [-5.7; +5.2] | 0.958 | +0.4 [-6.7; +7.2] | 0.864 | +0.2 [-5.1; +5.5] | 0.908 |
| LocateAnything | +0.7 [-6.3; +7.3] | 0.834 | +2.6 [-3.5; +9.2] | 0.428 | +1.7 [-4.2; +7.3] | 0.538 |

### combinacao contra sem_tipo, medios e grandes

| modelo | cobertura | p | precisao | p | F1 | p |
|---|---|---|---|---|---|---|
| YOLO11n COCO | -3.4 [-11.3; +5.0] | 0.444 | -1.3 [-8.2; +5.8] | 0.744 | -2.6 [-8.8; +3.9] | 0.466 |
| EfficientDet-D0 COCO | -2.2 [-9.6; +5.7] | 0.618 | -3.0 [-11.0; +5.1] | 0.464 | -2.6 [-9.4; +4.0] | 0.438 |
| Faster R-CNN COCO | -0.2 [-6.8; +6.2] | 0.952 | +1.3 [-5.0; +7.6] | 0.728 | +0.9 [-4.6; +6.5] | 0.818 |
| YOLO11n ajuste fino | +0.2 [-6.7; +7.8] | 0.974 | -1.3 [-6.9; +4.5] | 0.622 | -0.5 [-5.7; +4.7] | 0.828 |
| EfficientDet-D0 ajuste fino | -0.1 [-8.1; +8.1] | 0.974 | -5.1 [-12.1; +2.2] | 0.164 | -2.2 [-8.8; +4.2] | 0.504 |
| Faster R-CNN ajuste fino | -1.7 [-6.8; +3.1] | 0.500 | -3.8 [-10.5; +2.7] | 0.248 | -2.9 [-8.0; +2.2] | 0.248 |
| LocateAnything | +0.8 [-5.3; +7.1] | 0.776 | -0.2 [-6.6; +5.9] | 0.958 | +0.3 [-5.5; +5.6] | 0.890 |

Contrastes no total: 189 (7 modelos x 3 estratos x 3 faixas x 3 medidas). Com intervalo fora do zero: 7. Por estrato: so_gota 1/63, so_nevoa 6/63, combinacao 0/63.
So gota contra sem tipo, medios e grandes: estimativa negativa em 7/7 modelos na cobertura e 6/7 na precisao.

## A2, outros cortes de score (`precisao_cortes.csv`)

Corte otimo = o que maximiza o F1 do detector no controle inteiro, todos os tamanhos, grade de 0,05 a 0,95 (empate: o menor). LocateAnything: sem score, so a linha `sem_score` (igual ao 0,3 do `precisao_chuva_controle.csv`).

| modelo | corte otimo | F1 do controle no otimo |
|---|---|---|
| YOLO11n COCO | 0.15 | 0.4489 |
| EfficientDet-D0 COCO | 0.25 | 0.3614 |
| Faster R-CNN COCO | 0.60 | 0.5868 |
| YOLO11n ajuste fino | 0.30 | 0.6651 |
| EfficientDet-D0 ajuste fino | 0.30 | 0.4944 |
| Faster R-CNN ajuste fino | 0.70 | 0.7480 |
| LocateAnything | sem score | - |

Grupo inteiro, medios e grandes, chuva menos controle (pp; `*` fora do zero):

| modelo | medida | 0,2 | 0,3 | 0,4 | 0,5 | otimo |
|---|---|---|---|---|---|---|
| YOLO11n COCO | cobertura | -3.5* | -3.4* | -3.4* | -3.0* | 0.15: -3.4* |
| YOLO11n COCO | precisao | -2.8* | -2.6* | -1.3 | -0.7 | 0.15: -2.8* |
| YOLO11n COCO | f1 | -3.2* | -3.3* | -3.2* | -3.1* | 0.15: -3.1* |
| EfficientDet-D0 COCO | cobertura | -1.5 | -0.8 | -0.6 | -0.1 | 0.25: -1.2 |
| EfficientDet-D0 COCO | precisao | -4.4* | -3.2* | -2.1* | -0.2 | 0.25: -3.7* |
| EfficientDet-D0 COCO | f1 | -3.4* | -1.6 | -1.0 | -0.1 | 0.25: -2.3* |
| Faster R-CNN COCO | cobertura | -4.6* | -5.0* | -5.4* | -5.4* | 0.60: -5.5* |
| Faster R-CNN COCO | precisao | -4.6* | -4.0* | -3.9* | -2.7* | 0.60: -2.5* |
| Faster R-CNN COCO | f1 | -5.0* | -4.5* | -4.6* | -3.9* | 0.60: -4.0* |
| YOLO11n ajuste fino | cobertura | -4.7* | -5.1* | -5.1* | -4.7* | 0.30: -5.1* |
| YOLO11n ajuste fino | precisao | -2.7* | -2.2* | -1.3* | -0.7 | 0.30: -2.2* |
| YOLO11n ajuste fino | f1 | -3.6* | -3.8* | -3.7* | -3.6* | 0.30: -3.8* |
| EfficientDet-D0 ajuste fino | cobertura | -3.6* | -3.1* | -1.6 | -0.4 | 0.30: -3.1* |
| EfficientDet-D0 ajuste fino | precisao | -5.3* | -4.1* | -2.7* | -1.5* | 0.30: -4.1* |
| EfficientDet-D0 ajuste fino | f1 | -4.6* | -3.5* | -2.0* | -0.7 | 0.30: -3.5* |
| Faster R-CNN ajuste fino | cobertura | -2.7* | -3.1* | -3.2* | -3.5* | 0.70: -4.8* |
| Faster R-CNN ajuste fino | precisao | -6.9* | -5.6* | -4.7* | -4.1* | 0.70: -3.0* |
| Faster R-CNN ajuste fino | f1 | -5.6* | -4.7* | -4.0* | -3.8* | 0.70: -4.0* |

Quantos dos 6 detectores tem o intervalo fora do zero (negativo), medios e grandes, por corte:

| recorte | medida | 0,2 | 0,3 | 0,4 | 0,5 | otimo |
|---|---|---|---|---|---|---|
| grupo | cobertura | 5/6 | 5/6 | 4/6 | 4/6 | 5/6 |
| grupo | precisao | 6/6 | 6/6 | 5/6 | 3/6 | 6/6 |
| grupo | f1 | 6/6 | 5/6 | 5/6 | 4/6 | 6/6 |
| so_gota | cobertura | 5/6 | 5/6 | 4/6 | 4/6 | 5/6 |
| so_gota | precisao | 5/6 | 5/6 | 3/6 | 2/6 | 5/6 |
| so_gota | f1 | 6/6 | 5/6 | 5/6 | 4/6 | 6/6 |
| sem_tipo | cobertura | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| sem_tipo | precisao | 2/6 | 2/6 | 0/6 | 0/6 | 0/6 |
| sem_tipo | f1 | 2/6 | 2/6 | 1/6 | 0/6 | 1/6 |
| so_nevoa | cobertura | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| so_nevoa | precisao | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| so_nevoa | f1 | 0/6 | 1/6 | 0/6 | 0/6 | 1/6 |
| combinacao | cobertura | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| combinacao | precisao | 3/6 | 2/6 | 1/6 | 0/6 | 1/6 |
| combinacao | f1 | 2/6 | 1/6 | 0/6 | 1/6 | 0/6 |

Todos os tamanhos, mesma contagem:

| recorte | medida | 0,2 | 0,3 | 0,4 | 0,5 | otimo |
|---|---|---|---|---|---|---|
| grupo | cobertura | 3/6 | 3/6 | 3/6 | 3/6 | 3/6 |
| grupo | precisao | 3/6 | 4/6 | 3/6 | 2/6 | 4/6 |
| grupo | f1 | 4/6 | 3/6 | 3/6 | 3/6 | 4/6 |
| so_gota | cobertura | 3/6 | 3/6 | 3/6 | 2/6 | 3/6 |
| so_gota | precisao | 3/6 | 3/6 | 2/6 | 2/6 | 3/6 |
| so_gota | f1 | 3/6 | 3/6 | 3/6 | 2/6 | 3/6 |

## A3a, AP50 (`ap50_chuva_controle.csv`)

AP50 e mAP nas mesmas reamostras, todas as caixas (sem corte), classes comuns aos dois lados. Conferencia: o AP50 de cada grupo bate com o `AP50_tide` do `erros_tide.csv` (o `metrics.json` e' do conjunto inteiro da run, nao do recorte sem as imagens descartadas; o TIDE divide pelas classes da verdade quando a classe sem objeto tem caixa prevista, e so pelas que tem objeto quando nao tem); o mAP do grupo reproduz o `chuva_controle.csv`, intervalo inclusive.

| modelo | recorte | AP50 chuva | AP50 controle | AP50 dif [ic95] | p | mAP dif [ic95] |
|---|---|---|---|---|---|---|
| YOLO11n COCO | grupo | 26.5 | 24.9 | +1.5 [-2.1; +5.7] | 0.402 | +1.6 [-0.7; +4.5] |
| YOLO11n COCO | so_gota | 26.2 | 25.9 | +0.4 [-6.7; +7.8] | 0.892 | +0.7 [-3.8; +5.4] |
| YOLO11n COCO | sem_tipo | 27.6 | 25.6 | +2.0 [-4.6; +10.4] | 0.496 | +2.5 [-2.2; +8.1] |
| YOLO11n COCO | so_nevoa | 35.1 | 29.1 | +5.9 [-10.8; +20.1] | 0.514 | +5.9 [-5.9; +16.1] |
| YOLO11n COCO | combinacao | 27.2 | 29.5 | -2.4 [-13.5; +6.9] | 0.708 | -2.0 [-9.2; +4.5] |
| EfficientDet-D0 COCO | grupo | 22.9 | 20.0 | +3.0 [-0.7; +6.7] | 0.116 | +1.5 [-0.5; +4.0] |
| EfficientDet-D0 COCO | so_gota | 23.2 | 20.6 | +2.6 [-3.8; +10.0] | 0.398 | +0.3 [-3.0; +4.5] |
| EfficientDet-D0 COCO | sem_tipo | 24.3 | 20.8 | +3.5 [-3.3; +12.9] | 0.306 | +3.1 [-1.4; +9.1] |
| EfficientDet-D0 COCO | so_nevoa | 30.6 | 22.4 | +8.2 [-8.0; +22.3] | 0.320 | +5.8 [-4.5; +14.4] |
| EfficientDet-D0 COCO | combinacao | 18.6 | 22.5 | -3.9 [-14.4; +4.5] | 0.482 | -3.3 [-9.5; +2.5] |
| Faster R-CNN COCO | grupo | 37.5 | 39.4 | -2.0 [-6.3; +3.0] | 0.506 | -1.1 [-3.4; +1.7] |
| Faster R-CNN COCO | so_gota | 38.5 | 39.8 | -1.3 [-8.4; +7.6] | 0.848 | -0.7 [-4.5; +4.5] |
| Faster R-CNN COCO | sem_tipo | 36.5 | 39.0 | -2.5 [-9.6; +7.8] | 0.780 | -0.7 [-4.9; +5.2] |
| Faster R-CNN COCO | so_nevoa | 48.7 | 44.3 | +4.4 [-15.5; +20.5] | 0.706 | +1.9 [-9.5; +12.0] |
| Faster R-CNN COCO | combinacao | 35.8 | 45.9 | -10.1 [-23.6; +1.7] | 0.112 | -5.6 [-12.8; +1.9] |
| YOLO11n ajuste fino | grupo | 46.7 | 47.5 | -0.8 [-5.3; +4.4] | 0.788 | -0.3 [-3.0; +2.9] |
| YOLO11n ajuste fino | so_gota | 45.5 | 48.2 | -2.7 [-10.3; +6.0] | 0.564 | -0.6 [-5.6; +5.2] |
| YOLO11n ajuste fino | sem_tipo | 49.1 | 49.0 | +0.0 [-8.2; +11.2] | 0.760 | +0.4 [-4.7; +7.3] |
| YOLO11n ajuste fino | so_nevoa | 46.2 | 48.6 | -2.4 [-20.2; +12.3] | 0.722 | -0.3 [-12.8; +10.1] |
| YOLO11n ajuste fino | combinacao | 62.8 | 51.4 | +11.4 [-1.5; +22.6] | 0.088 | +2.6 [-5.9; +10.6] |
| EfficientDet-D0 ajuste fino | grupo | 31.4 | 29.8 | +1.6 [-2.4; +6.6] | 0.414 | +0.7 [-1.8; +3.7] |
| EfficientDet-D0 ajuste fino | so_gota | 30.2 | 30.7 | -0.5 [-6.6; +7.0] | 0.962 | -0.9 [-4.5; +4.2] |
| EfficientDet-D0 ajuste fino | sem_tipo | 36.4 | 31.5 | +4.9 [-3.7; +16.1] | 0.258 | +3.1 [-2.4; +9.9] |
| EfficientDet-D0 ajuste fino | so_nevoa | 31.6 | 31.8 | -0.3 [-15.6; +15.2] | 0.950 | +1.7 [-9.6; +12.3] |
| EfficientDet-D0 ajuste fino | combinacao | 26.6 | 32.5 | -5.9 [-18.0; +4.6] | 0.306 | -5.7 [-14.1; +1.0] |
| Faster R-CNN ajuste fino | grupo | 58.8 | 59.8 | -1.1 [-6.4; +3.8] | 0.706 | -1.0 [-4.3; +2.2] |
| Faster R-CNN ajuste fino | so_gota | 61.0 | 60.2 | +0.8 [-7.1; +9.5] | 0.806 | -1.2 [-6.4; +4.8] |
| Faster R-CNN ajuste fino | sem_tipo | 56.8 | 60.8 | -4.0 [-12.7; +8.2] | 0.552 | -1.5 [-6.8; +6.5] |
| Faster R-CNN ajuste fino | so_nevoa | 62.8 | 62.7 | +0.1 [-19.5; +16.1] | 0.908 | +0.1 [-12.8; +11.7] |
| Faster R-CNN ajuste fino | combinacao | 68.3 | 65.0 | +3.3 [-10.8; +15.2] | 0.648 | +4.8 [-4.0; +13.7] |

- grupo: AP50 com intervalo fora do zero em 0/6 modelos; mAP em 0/6.
- so_gota: AP50 com intervalo fora do zero em 0/6 modelos; mAP em 0/6.
- sem_tipo: AP50 com intervalo fora do zero em 0/6 modelos; mAP em 0/6.
- so_nevoa: AP50 com intervalo fora do zero em 0/6 modelos; mAP em 0/6.
- combinacao: AP50 com intervalo fora do zero em 0/6 modelos; mAP em 0/6.

## A3b, score das caixas certas (`score_acertos.csv`)

Caixa certa: IoU >= 0,5, classe certa, casamento do COCO, todas as caixas gravadas. Diferenca do score medio, chuva menos controle, grupo, em pontos de score x100.

| modelo | faixa | caixas certas chuva | media chuva | media controle | dif media [ic95] | p | dif mediana [ic95] |
|---|---|---|---|---|---|---|---|
| YOLO11n COCO | todos | 5240 | 0.360 | 0.361 | -0.0 [-1.1; +1.0] | 0.906 | +0.2 [-2.2; +2.1] |
| YOLO11n COCO | medio_grande | 3980 | 0.429 | 0.444 | -1.4* [-2.7; -0.2] | 0.026 | -3.1* [-5.7; -0.5] |
| EfficientDet-D0 COCO | todos | 4201 | 0.381 | 0.376 | +0.4 [-0.4; +1.2] | 0.346 | +1.4 [-0.1; +2.8] |
| EfficientDet-D0 COCO | medio_grande | 3486 | 0.422 | 0.425 | -0.3 [-1.2; +0.7] | 0.558 | +0.1 [-1.5; +1.9] |
| Faster R-CNN COCO | todos | 6115 | 0.728 | 0.741 | -1.3* [-2.2; -0.4] | 0.004 | -1.0* [-2.2; -0.1] |
| Faster R-CNN COCO | medio_grande | 3891 | 0.801 | 0.829 | -2.8* [-4.0; -1.8] | 0.000 | -1.2* [-1.8; -0.7] |
| YOLO11n ajuste fino | todos | 7116 | 0.481 | 0.496 | -1.5* [-2.4; -0.7] | 0.000 | -1.7* [-3.1; -0.6] |
| YOLO11n ajuste fino | medio_grande | 4301 | 0.593 | 0.620 | -2.7* [-3.9; -1.6] | 0.000 | -2.7* [-5.0; -1.0] |
| EfficientDet-D0 ajuste fino | todos | 5417 | 0.536 | 0.529 | +0.7 [-0.4; +1.7] | 0.212 | +0.1 [-1.1; +1.3] |
| EfficientDet-D0 ajuste fino | medio_grande | 3853 | 0.622 | 0.611 | +1.1 [-0.1; +2.2] | 0.092 | +4.2* [+0.8; +8.6] |
| Faster R-CNN ajuste fino | todos | 7457 | 0.830 | 0.842 | -1.2* [-2.0; -0.4] | 0.000 | -0.5 [-1.2; +0.1] |
| Faster R-CNN ajuste fino | medio_grande | 4255 | 0.894 | 0.911 | -1.7* [-2.5; -0.9] | 0.000 | -0.2* [-0.3; -0.1] |

LocateAnything: sem score, nao se aplica.
- todos: media do score cai com intervalo fora do zero em 3/6 detectores; sobe em 0/6.
- medio_grande: media do score cai com intervalo fora do zero em 4/6 detectores; sobe em 0/6.

## A3c, cobertura por corte (`cobertura_por_corte.csv`)

Cortes de 0,05 a 0,90 (18), grupo inteiro. Casamento feito uma vez com todas as caixas; o corte 0,3 reproduz o `precisao_chuva_controle.csv`.

| modelo | faixa | cortes com dif < 0 | cortes com ic fora do zero (neg.) | cortes com ic fora do zero (pos.) | dif em 0,05 | 0,30 | 0,60 | 0,90 |
|---|---|---|---|---|---|---|---|---|
| YOLO11n COCO | todos | 18/18 | 0 | 0 | -0.8 | -0.5 | -0.4 | -0.1 |
| YOLO11n COCO | medio_grande | 18/18 | 15 | 0 | -3.4* | -3.4* | -2.4* | -0.3 |
| EfficientDet-D0 COCO | todos | 6/18 | 0 | 0 | +0.1 | +0.8 | +0.1 | -0.0 |
| EfficientDet-D0 COCO | medio_grande | 17/18 | 0 | 0 | -1.4 | -0.8 | -1.0 | -0.0 |
| Faster R-CNN COCO | todos | 18/18 | 18 | 0 | -3.6* | -4.0* | -3.6* | -2.9* |
| Faster R-CNN COCO | medio_grande | 18/18 | 18 | 0 | -3.4* | -5.0* | -5.5* | -6.3* |
| YOLO11n ajuste fino | todos | 18/18 | 12 | 0 | -1.9* | -3.6* | -1.3 | -0.6* |
| YOLO11n ajuste fino | medio_grande | 18/18 | 18 | 0 | -2.7* | -5.1* | -4.5* | -1.7* |
| EfficientDet-D0 ajuste fino | todos | 8/18 | 0 | 5 | -0.1 | -0.9 | +1.2 | +1.0 |
| EfficientDet-D0 ajuste fino | medio_grande | 10/18 | 7 | 0 | -3.2* | -3.1* | +0.5 | +0.3 |
| Faster R-CNN ajuste fino | todos | 18/18 | 18 | 0 | -3.1* | -3.6* | -3.8* | -3.7* |
| Faster R-CNN ajuste fino | medio_grande | 18/18 | 18 | 0 | -2.5* | -3.1* | -4.1* | -5.2* |

LocateAnything: sem score, nao se aplica.

## A4, multiplas comparacoes (`multiplas_comparacoes.csv`, `multiplas_comparacoes_resumo.csv`)

Familia: chuva menos controle em {cobertura, precisao, F1} x {todos, pequeno, medio_grande} x {grupo, so_gota, so_nevoa, sem_tipo, combinacao} x 7 modelos, corte 0,3 (LocateAnything: todas as caixas). p do bootstrap = 2 x min(fracao <= 0, fracao >= 0), de 1.000 reamostras. Alfa 0,05.

| agrupamento | valor | n | p < 0,05 | Holm | BH | Holm (p conserv.) | BH (p conserv.) |
|---|---|---|---|---|---|---|---|
| total | toda a familia | 315 | 101 | 55 | 77 | 0 | 70 |
| medida | cobertura | 105 | 33 | 19 | 25 | 0 | 23 |
| medida | f1 | 105 | 36 | 22 | 30 | 0 | 29 |
| medida | precisao | 105 | 32 | 14 | 22 | 0 | 18 |
| faixa | medio_grande | 105 | 47 | 29 | 34 | 0 | 32 |
| faixa | pequeno | 105 | 24 | 13 | 18 | 0 | 16 |
| faixa | todos | 105 | 30 | 13 | 25 | 0 | 22 |
| recorte | combinacao | 63 | 3 | 0 | 2 | 0 | 0 |
| recorte | grupo | 63 | 43 | 34 | 41 | 0 | 39 |
| recorte | sem_tipo | 63 | 12 | 0 | 4 | 0 | 2 |
| recorte | so_gota | 63 | 34 | 21 | 28 | 0 | 27 |
| recorte | so_nevoa | 63 | 9 | 0 | 2 | 0 | 2 |

Atencao: 55 das 315 comparacoes tem p = 0 (todas as 1.000 reamostras do mesmo lado). Com 1.000 reamostras o menor p diferente de zero e' 0,002, e o limiar de Bonferroni com 315 comparacoes e' 0.00016. Entao o Holm so deixa passar quem tem p = 0: os 55 que passam no Holm sao exatamente os de p = 0. A coluna `p_conservador` (2 x (k + 1) / (B + 1), nunca zero) mostra o outro extremo: Holm 0 e BH 70. O Holm fica indeciso com B = 1.000; com B de uns 20.000 o p minimo cai abaixo do limiar e a resposta aparece. Isso nao foi rodado: as analises usam 1.000 reamostras.

Por medida x faixa x recorte (n = 7 modelos em cada celula; nominal / Holm / BH):

| medida | faixa | grupo | so_gota | so_nevoa | sem_tipo | combinacao |
|---|---|---|---|---|---|---|
| cobertura | todos | 4/3/4 | 3/2/3 | 3/0/1 | 1/0/0 | 0/0/0 |
| cobertura | pequeno | 4/3/4 | 3/3/3 | 2/0/0 | 1/0/1 | 0/0/0 |
| cobertura | medio_grande | 6/5/6 | 6/3/3 | 0/0/0 | 0/0/0 | 0/0/0 |
| precisao | todos | 5/3/5 | 3/0/2 | 0/0/0 | 1/0/1 | 0/0/0 |
| precisao | pequeno | 3/1/1 | 1/0/1 | 0/0/0 | 1/0/0 | 0/0/0 |
| precisao | medio_grande | 7/6/7 | 6/4/4 | 0/0/0 | 3/0/0 | 2/0/1 |
| f1 | todos | 4/3/4 | 3/2/3 | 2/0/1 | 1/0/1 | 0/0/0 |
| f1 | pequeno | 4/4/4 | 3/2/3 | 1/0/0 | 1/0/1 | 0/0/0 |
| f1 | medio_grande | 6/6/6 | 6/5/6 | 1/0/0 | 3/0/0 | 1/0/1 |

Sobreviventes do BH com diferenca negativa (chuva pior): 77 de 77.

## Alertas

- AP50 e mAP: a diferenca chuva menos controle fica dentro do acaso em todos os recortes e modelos (0 de 6 no grupo e em cada estrato). Em 3 de 6 detectores o grupo tem AP50 da chuva acima do controle (YOLO11n COCO +1,5, EfficientDet-D0 COCO +3,0, EfficientDet-D0 ajuste fino +1,6), todos com intervalo que cruza o zero. Chuva ajudar o detector e' contrario ao esperado; o mAP do grupo reproduz o `chuva_controle.csv`, entao nao parece bug de mapeamento. Hipotese, nao conclusao: AP mede ranking e e' ruidoso com poucas imagens por estrato (so nevoa 56, combinacao 60), e classes raras entram na media.
- A4: o Holm depende do piso do p com 1.000 reamostras (ver A4 acima). Nao tratar "55 sobrevivem ao Holm" como resultado sem rodar com mais reamostras.
- A1: nenhum contraste de so gota contra sem tipo fica fora do acaso em cobertura ou precisao nos medios e grandes, exceto cobertura do Faster R-CNN ajuste fino (p = 0,036, 1 de 14 testes sem correcao). A direcao e' a mesma (negativa) na cobertura dos 7 modelos. Os 7 contrastes fora do zero em 189 sao 1 de so gota e 6 de so nevoa, e 189 x 0,05 daria uns 9 por acaso. Nao sustenta "gota perde mais que sem tipo" com teste; sustenta "mesma direcao nos sete".
- A2/A3c: o padrao dos medios e grandes se mantem nos outros cortes no YOLO11n (os dois) e nos Faster R-CNN (os dois). No EfficientDet-D0 a cobertura some a partir de 0,4 (COCO nem aparece em 0,2). O corte otimo muda muito (0,15 a 0,70).
- Tabelas `ap50_chuva_controle.csv` dos dois ajustes finos (YOLO11n e EfficientDet-D0) trazem linhas extras `AP50_pequeno`, `AP50_medio`, `AP50_grande` de uma versao anterior do script (nao pedidas, nao conferidas contra outra fonte). As linhas `AP50` e `mAP` dessas runs foram geradas pela versao com quatro faixas, e a versao final (so `todos`) deu diferenca zero contra ela no YOLO11n COCO (60 valores). Rodar o script de novo nessas duas runs deixa as tabelas uniformes.
- A3a conferencia: o AP50 do grupo bate com o `AP50_tide` do `erros_tide.csv` (o script aborta se a diferenca passar de 5e-4; as vistas no log ficaram abaixo de 4e-5). O TIDE ora divide pelas 8 classes da verdade, ora so pelas que tem objeto: a convencao fica registrada em `ap50_chuva_controle.json`.

## Scripts (`experimentos/deteccao/`) e como rodar so uma run nova

Cada script recebe um ou mais `run_id` e troca so as linhas desses `run_id` na tabela da pasta da familia (raiz, subpasta do treino ou `locateanything/`). Para a run nova do EfficientDet-D0 com ajuste fino, `R` = o run_id dela (a run precisa ter `manifest.json` concluido, `predictions.json` e `metrics.json`, e `erros_por_imagem.csv`/`erros_tide.csv` do `decompor_erros.py` na subpasta do treino dela para as conferencias):

    python experimentos/deteccao/precisao_cortes.py R         # A2 (e a prova de reproducao; precisa do precisao_chuva_controle.csv da run)
    python experimentos/deteccao/interacao_estratos.py R      # A1
    python experimentos/deteccao/ap50_chuva_controle.py R     # A3a (uns 10 a 40 min)
    python experimentos/deteccao/score_acertos.py R           # A3b
    python experimentos/deteccao/cobertura_por_corte.py R     # A3c
    python experimentos/deteccao/multiplas_comparacoes.py <os 7 run_ids>   # A4, troca o run_id do EfficientDet-D0 ajuste fino na lista MODELOS do script ou passa os 7 como argumento

Antes, `comparar_precisao.py` tem de ter gerado o `precisao_chuva_controle.csv` da run nova: o A2 e o A3c conferem contra ele e abortam se a diferenca passar de 5e-5.
Codigo comum: `analises_comum.py`. Refatoracao sem mudar comportamento: `comparar_precisao.py` (funcoes `casar` e `bootstrap` extraidas, `comparar_run(..., com_p=False)`) e `bootstrap.py` (`precisao_remontada`, `aplicar_referencia`, `p_bootstrap`). `comparar_grupos.py` e `comparar_destino.py` nao foram tocados nem rodados. Nenhuma tabela antiga mudou (`git status` mostra so as duas modificacoes de codigo e arquivos novos).
