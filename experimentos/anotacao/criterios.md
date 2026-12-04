# Critérios de anotação

Como decidir cada rótulo no `anotar.py`. Vale igual para todo anotador e para todas as imagens.

```
python experimentos/anotacao/anotar.py --anotador <seu_nome>
```

A anotação é por imagem e aceita mais de um rótulo: uma mesma imagem pode ter gota e reflexo,
por exemplo.

## Princípios

- **Marque o que você vê, não o que você sabe.** "Estava chovendo forte, então deve ter rastro"
  não vale.
- **Janela no tamanho normal, sem zoom.** Se você precisa procurar para achar, não marque. Isso é
  o que faz dois anotadores concordarem.
- **Regra nova vai para esta página**, com uma imagem de exemplo. A primeira e a última imagem
  seguem a mesma regra.

## Nada marcado, descartar ou dúvida

| Situação | O que fazer |
|---|---|
| Tem sinal de chuva (chão molhado, poça, água no capô), mas nenhum dos três tipos aparece | Nada marcado e Enter. É uma resposta: "chuva sem nenhum dos três". |
| Nenhum sinal de chuva (o rótulo `rainy` do BDD100K está errado), ou a imagem não serve (preta, corrompida) | **0**, descartar |
| Você vê algo, mas não sabe se cumpre a regra | Marque o seu melhor palpite **e** aperte **D** |

A dúvida nunca substitui o palpite. As imagens com D são revistas juntas no fim do piloto, e a
dúvida que se repete vira regra nova aqui.

## 1. Névoa

Um véu claro entre a câmera e o fundo: o que está longe fica mais claro, acinzentado e sem
contraste que o que está perto.

- **Teste:** compare o perto com o longe. Prédios, árvores e carros no fim da rua desbotam,
  enquanto os da frente continuam nítidos.
- **Na dúvida, não marque** (regra do piloto). Só é névoa quando o fundo desbota
  **claramente** em relação ao perto. Dia nublado, fim de tarde ou a distância normal de uma rua
  de cidade não bastam. No piloto, a névoa foi o rótulo marcado a mais.
- **Conta:** spray dos pneus encobrindo um carro ou parte da pista. É a mesma física, água
  suspensa no ar espalhando a luz.
- **À noite:** um brilho leitoso em volta das luzes. A escuridão sozinha não é névoa.
- **Não conta:** céu cinza sozinho, que é nuvem. Olhe os objetos do fundo, não o céu.
- **Não conta:** imagem borrada por igual, perto e longe, sem o véu claro. Se o borrado vem de
  água no vidro, é gota na lente. Se não há sinal de água (movimento, foco), não marque nada.

## 2. Rastro

Linhas finas e inclinadas da chuva caindo, visíveis no ar, contra um fundo escuro ou na frente
de uma luz.

- **Não conta:** marca do limpador no vidro. É água ou sujeira no vidro, não chuva caindo: veja
  gota na lente.
- **Não conta:** raios em estrela em volta das luzes.

## 3. Gota na lente

Água presa no para-brisa **sobre a parte da imagem que mostra a cena**. O para-brisa faz o papel
da lente da câmera.

- **Como reconhecer:** a gota no para-brisa aparece desfocada e fica "por cima" de tudo, como
  bolinhas borradas. À noite, cada gota vira um círculo de luz. De dia, manchas e película
  d'água no vidro também contam.
- **À noite:** marque quando dá para ver as gotas no vidro, vários
  círculos ou pontos de luz espalhados sobre a cena, mais do que as fontes de luz explicam.
  Luz esticada em raios, arco do limpador ou véu sem gota visível **não** contam: é a luz se
  espalhando no vidro, que acontece também com o vidro seco e sujo, como o farol em estrela do
  reflexo. Pontinhos finos brilhando perto de uma luz, com o asfalto seco, são poeira e também
  não contam.
- **Não conta:** gota sobre o capô ou o painel do próprio carro, mesmo que esteja no vidro, logo
  abaixo do limpador. Ali nunca há objeto para detectar.
- **Não conta:** gota no vidro de outro carro.
- **Diferença para a gota no capô:** a gota do lado de fora, no capô, aparece nítida numa
  superfície embaixo da imagem. A do para-brisa aparece borrada.

## 4. Reflexo (atributo secundário)

O chão molhado (asfalto ou poça) espelhando uma luz ou um objeto que dá para reconhecer: farol,
lanterna, poste, carro, placa, árvore.

**Mesmo fraco, conta** (regra do piloto). Uma lanterna, um farol ou um sinal
espelhado no asfalto molhado conta, ainda que seja só uma mancha de cor no chão embaixo da luz.
No piloto, o reflexo foi o rótulo esquecido com mais frequência.

| Caso | Conta? |
|---|---|
| Poça ou asfalto espelhando farol, lanterna, carro, placa | Sim |
| Asfalto só brilhante, sem nada reconhecível | Não |
| Céu refletido no capô do próprio carro | Não |
| Céu refletido em outros carros, janelas, vitrines | Não, acontece em qualquer clima |
| Farol esticado ou em estrela | Não, é a luz se espalhando no vidro ou na lente |

O reflexo não vira estrato. Serve para conferir se um estrato pior não é só o que tem mais
reflexo. Com chuva, o chão quase sempre está molhado, então espere marcar reflexo na maioria das
imagens.

## Não se anota

- **Pouca luz.** Vem do `timeofday` do BDD100K (`daytime`, `night`, `dawn/dusk`), que o
  `avaliar.py` já usa.
- **Limpador na frente da cena.** Não marque nada por ele, mesmo que tape um carro. É uma oclusão
  fora dos três tipos. Fica registrado aqui como observação: aparece em `b651ca9e-a11f85d6.jpg`
  e `c8a5c2cd-c1d58c72.jpg`.

## Imagens-âncora

Da pasta `val` do BDD100K. As imagens não entram no repositório: a licença da base não permite
redistribuir.

| Imagem | O que mostra |
|---|---|
| `c37360b7-35a6b33c.jpg` | Gota na lente, caso claro, de dia |
| `b275c028-6a0665cb.jpg` | Gota na lente de noite (círculos de luz) e reflexo das lanternas no asfalto |
| `b651ca9e-a11f85d6.jpg` | Gota só no vidro sobre o capô, abaixo do limpador: **não** conta |
| `b29c2372-b53a797c.jpg` | Gota no capô por fora e céu refletido no capô: **nenhum** dos dois conta |
| `c5b2506d-d7479cbb.jpg` | Reflexo na poça e nenhum dos três tipos: nada marcado, não descarta |
| `b953ef60-6c2cb9a1.jpg` | Reflexo pelas lanternas no asfalto. A estrela em volta dos faróis não conta |
| `c8a5c2cd-c1d58c72.jpg` | Céu cinza com o fundo nítido: **não** é névoa |
| `b4b7133e-94c56651.jpg` | Candidata a névoa (o fim da rua desbota). A confirmar no piloto |
| `c179d309-0e034578.jpg` | Névoa de dia: o fim da avenida desbota e os carros da frente seguem nítidos. Reflexo dos faróis à esquerda |
| `b1e1a7b8-b397c445.jpg` | Névoa de dia: spray dos carros e fundo desbotado depois do viaduto |
| `c30f959a-bd87aa16.jpg` | Gota na lente clara de dia: gotas e escorridos no para-brisa sobre a cena |
| `c0c283d7-06fc47f0.jpg` | Reflexo forte à noite: luzes e sinais espelhados no asfalto molhado |
| `b27fdbad-ae939e31.jpg` | Gota na lente à noite: dezenas de círculos de luz no terço de cima. As gotas do capô não contam |
| `c94d86ee-e18fa7ec.jpg` | Luz dos postes esticada em raios, sem gota visível: **não** é gota |
| `c20ae70f-1c40dc28.jpg` | Foco no vidro, pontinhos de poeira perto do poste e risco do limpador: **nada** marcado |

As quatro de `c179d309` a `c0c283d7` saíram do piloto. As três últimas saíram da regra da
noite. Ainda falta uma âncora clara de rastro.

## Casos ainda sem regra

Apareceram no piloto e ainda não foram decididos. Até lá, marque o melhor
palpite **e** aperte **D**:

- uma gota isolada, ou poucas, no vidro: quantas bastam para marcar gota na lente;
- neve derretendo em dia de sol: a água no chão ou no capô conta como sinal de chuva;
- pontos no vidro contra o sol, que podem ser gota ou poeira.
