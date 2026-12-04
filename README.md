# Sound Families · montador de set para DJ

Ferramenta pessoal que escuta a minha biblioteca de música (rekordbox), agrupa as faixas por "família sonora", aprende os **meus** estilos a partir de poucos exemplos e monta sets de DJ com transições boas e um arco de energia que conta uma história.

Ela é usada de verdade. Montei com ela os sets que toquei em festas entre outubro e novembro de 2026, e há 22 versões de set salvas. É uso pessoal: não é um produto, não tem deploy nem usuários além de mim.

![Montador de set com o set real de 32 faixas e o player](docs/prints/montador-set-player.png)

## O problema

Uma biblioteca de DJ cresce mais rápido do que a memória de quem toca. Na hora de montar um set, as perguntas são sempre as mesmas: "o que entra bem depois dessa?", "como saio do funk e chego no house sem quebrar a pista?", "esse set sobe e desce na hora certa?".

O rekordbox só ajuda com metadados (BPM e tom), e os gêneros que vêm nos arquivos são inconsistentes. Os modelos públicos de gênero também não conhecem o que eu toco: a taxonomia Discogs tem um único rótulo para funk brasileiro ("Favela Funk") e nada como "Funk House" ou "Funk Minimal".

## Como funciona

```mermaid
flowchart LR
    A[rekordbox master.db<br/>leitura via pyrekordbox] --> B[Áudio das faixas]
    B --> C[CLAP<br/>embedding 512-d<br/>4 janelas de 10 s]
    B --> D[MAEST Discogs-519<br/>estilos + embedding 768-d]
    B --> E[Demucs + Whisper<br/>voz e idioma]
    B --> F[librosa<br/>loudness, onsets, brilho]
    C --> G[UMAP 10-d] --> H[HDBSCAN<br/>famílias sonoras]
    C --> I[CLAP texto-áudio<br/>nomes das famílias e índice de energia]
    F --> I
    I --> J[5 momentos de set]
    D --> K[Modelo de estilos<br/>prior Discogs + kNN + limiar]
    E --> K
    L[Rótulos do usuário<br/>aba Estilos] --> K
    H --> M[Função de custo de transição<br/>tom · BPM · som · energia · estilo]
    K --> M
    J --> N[Busca local<br/>2-opt / or-opt / arco de energia]
    M --> N
    N --> O[Web app: próxima faixa, rotas,<br/>montador de set, player, mix MP3]
    N --> P[Playlists no rekordbox<br/>com backup antes]
```

1. **Leitura** do `master.db` do rekordbox com `pyrekordbox`, só leitura. Samples, loops, demos e mixes com mais de 15 min ficam de fora, e versões da mesma música (radio edit, extended) são unidas, mantendo a mais longa.
2. **Embeddings de áudio.** O CLAP (`laion/clap-htsat-unfused`) gera um vetor de 512 números por faixa (média de 4 janelas de 10 s, em 20/40/60/80% da música), guardado no ChromaDB. O MAEST (`mtg-upf/discogs-maest-30s-pw-129e-519l`) gera as probabilidades dos 519 estilos Discogs e um embedding de 768 números.
3. **Famílias.** UMAP reduz o CLAP para 10 dimensões (cosseno) e o HDBSCAN encontra os grupos. Faixas que o HDBSCAN marca como ruído vão para o centróide mais próximo, mas ficam marcadas. Os nomes ("Festive / Tamborzão Grooves") são escolhidos pelo próprio CLAP, comparando o centróide com frases de humor e textura.
4. **Energia e momentos.** Um índice combina CLAP texto-áudio ("peak time club banger" vs. "calm warm-up music") com loudness, onsets, percussão, brilho e BPM. Ele divide a biblioteca em Warm-up, Build-up, Main Floor, Peak Time e Closing.
5. **Estilos do usuário.** É um classificador multi-rótulo com 16 estilos meus. Combina um prior (os estilos Discogs que o MAEST ouviu e que correspondem ao meu estilo) com kNN sobre os embeddings MAEST das faixas que eu rotulei. Um limiar por vizinhança impede sugestões só porque a faixa "está perto de algum exemplo". Cada rótulo novo recalcula tudo no navegador.
6. **Custo de transição e otimização.** Cada par de faixas tem um custo que soma tom (roda Camelot), BPM (com meio e dobro de tempo), som (distância CLAP), energia e estilo. O set é ordenado por busca local.
7. **Web app** em JavaScript puro, sem framework, que funciona offline. Tem as abas Próxima faixa, Energia × BPM, Rotas entre famílias, Montador de set (com player de dois decks e crossfade), Estilos e Mapa 2D. O mesmo set fica sincronizado entre o PC e o celular.
8. **Servidor MCP** (`rekordbox_mcp.py`), só leitura, com 5 ferramentas (listar e buscar faixas, estatísticas da coleção, playlists e suas faixas). Com ele, o Claude consulta a biblioteca em linguagem natural ("o que tem na playlist X?", "quantas faixas sem tom?").

## Decisões técnicas e por quê

| Decisão | Por quê |
|---|---|
| **CLAP** para o "som" | Embedding de áudio treinado junto com texto. A mesma representação serve para medir similaridade entre faixas e para dar nomes e notas de energia com frases ("high energy peak time"). O `larger_clap_music` do Hugging Face tinha pesos quebrados (similaridade texto-áudio ≈ 0), por isso uso o `clap-htsat-unfused`. |
| **UMAP antes do HDBSCAN** | Em 512 dimensões as distâncias ficam parecidas entre si (maldição da dimensionalidade) e a estimativa de densidade do HDBSCAN fica ruim. O UMAP preserva a vizinhança local e entrega 10 dimensões em que a densidade faz sentido. Uso 10-d para agrupar e 2-d só para o mapa. |
| **HDBSCAN** e não k-means | Não pede o número de grupos, aceita grupos de formatos e densidades diferentes e diz quais faixas não pertencem a nenhum grupo (ruído). O ruído vira a marca "sem família clara" no app em vez de ser escondido. |
| **kNN com prior** para estilos | Tenho poucos exemplos por estilo (de 0 a 31) e estilos que não existem no Discogs. O prior do MAEST resolve quando não há exemplo, e o kNN aprende o meu gosto com 3 a 5 exemplos. O peso dos exemplos cresce com a quantidade (`w = min(0,85; 0,25 + 0,12·n)`). Não precisa de treino: cada rótulo novo vale na hora. |
| **Limiar por vizinhança** | Quando eu só tinha funk rotulado, o kNN puro chamava metade da biblioteca de Funk House: qualquer faixa ficava "mais perto do funk do que de nada". Por isso a faixa só ganha o estilo se estiver tão perto dos exemplos quanto costuma estar dos próprios vizinhos. A avaliação abaixo mede esse efeito. |
| **Função de custo com pesos à mão** | Tom 0,35, BPM 0,30, som 0,25 e energia 0,10, mais estilo 0,35. A ordem reflete o que se ouve na pista: tom que briga e BPM distante são os erros mais audíveis. Os pesos **não foram aprendidos**; foram ajustados ouvindo. O termo de estilo entrou depois de um set com transições "perfeitas" que não fazia sentido (ver Lições). |
| **Busca local** (guloso + 2-opt + or-opt) | Ordenar o set é um caminho hamiltoniano de custo mínimo (um caixeiro-viajante sem volta). Com 20 a 40 faixas, a busca local acha uma boa solução em milissegundos no navegador. O modo "arco" soma uma penalidade por fugir da curva de energia alvo (20 → pico de 90 aos 75% → 50) e por saltos de energia maiores que 20. |
| **Python + JS espelhados** | O custo existe em `ordem.py` (para as playlists do rekordbox) e em `cost.js` (para o app). Um `selfTest` compara os dois a cada carga do app. |
| **Nada de escrita silenciosa no rekordbox** | O app e o `familias.py` só leem. As playlists são gravadas num passo separado (`escrever_playlists.py --write`), com o rekordbox fechado e backup do banco antes. |

## Resultados da avaliação

Tudo abaixo é reproduzível com os scripts em [`avaliacao/`](avaliacao/). Eles **reimplementam linha a linha** a lógica do app (`estilos.js` e `cost.js`) e conferem que dão o mesmo resultado: o modelo de estilos bate 100% com o porte Python do próprio app (0 de 251 faixas diferem) e o custo bate com os valores gravados pelo Python (maior diferença 1,3·10⁻⁵).

> **Ressalva de tamanho:** a "verdade" são só **57 faixas revisadas por mim**, de um único anotador, concentradas em funk e brasilidades. Os intervalos de confiança são largos. Seis estilos têm ≥3 exemplos; dez têm 0 ou 1 e **não podem ser avaliados**.

### 1. Modelo de estilos: leave-one-out

Para cada faixa revisada, o rótulo dela sai do conjunto de exemplos (positivos, negativos e o limiar que usava esse rótulo), o modelo é recalculado com os demais e a previsão é comparada com o rótulo real.

![Estilos: modelo vs. baselines](docs/avaliacao/estilos_vs_baselines.png)

| Variante | Top-1 (IC 95%) | Top-3 | F1 macro (6 estilos) | Cobertura* |
|---|---|---|---|---|
| **Modelo do app** (prior + kNN + limiar) | **75%** (63–86%) | 96% | **0,74** (0,55–0,84) | 79% |
| Baseline: só prior Discogs/MAEST | 51% (37–63%) | 82% | 0,43 | 47% |
| Baseline: classe mais frequente | 54% (42–67%) | 84% | 0,12 | 100% |
| Ablação: kNN sem prior | 81% | 95% | 0,76 | 79% |
| Ablação: sem limiar por vizinhança | 88% | 98% | 0,77 | 96% |

\*Cobertura = faixas em que algum estilo passa de 0,5. Nas demais o app ainda mostra o melhor palpite, mas como "sugerido". O top-1 é 78% nas faixas com cobertura (45) e 67% nas sem cobertura (12).

- O modelo supera as duas baselines. No top-1, contra o prior, o modelo acerta 18 faixas que o prior erra e o prior acerta 4 que o modelo erra (McNemar exato, p = 0,004).
- O top-3 é alto em todas as variantes porque cada faixa tem 1 ou 2 estilos e quase todas são de 3 ou 4 estilos frequentes. Ele diz pouco.
- **As ablações sem prior ou sem limiar vão melhor nesta amostra, e não escondo isso.** A explicação está no que a amostra não mede: quase não há faixas de house rotuladas (3), então ela não vê o erro que o limiar evita. Na biblioteca não revisada (194 faixas), **sem o limiar 101 faixas receberiam algum estilo de funk; com ele, 6**. Das 108 faixas que o MAEST ouve como house, 61 virariam funk sem o limiar e 1 com ele. A ablação ganha no teste porque o teste é quase só funk.

![Matriz de confusão](docs/avaliacao/estilos_confusao.png)

**Funk vs. house.** É o ponto fraco. Das 14 faixas de Funk House, o modelo põe Funk House em primeiro em 6, Funk/Bass BR em 3 e algum house em 3. Funk House aparece no conjunto sugerido em 8 das 14 (F1 0,57). De 22 faixas só Funk/Bass BR, 5 recebem Funk House em primeiro. É coerente com a definição: Funk House é funk com bumbo reto, uma fronteira de ritmo que um embedding de 30 s captura mal. O prior sozinho nunca prevê Funk House, porque o estilo não existe no Discogs. O lado "house chamado de funk" não dá para medir com só 3 faixas de house rotuladas; a única evidência é o proxy da biblioteca não revisada, acima. Brasilidades também se confunde com Disco/Boogie (MPB com groove disco).

### 2. Famílias sonoras

![Silhueta das famílias](docs/avaliacao/familias_silhueta.png)

- **Silhueta** das 8 famílias do app no espaço CLAP (cosseno): **0,11**. Com os rótulos embaralhados, o valor é −0,08. As famílias têm estrutura real, mas se sobrepõem bastante, o que é esperado para música: os gêneros de uma pista de dança formam um contínuo. "Raw / Distorted Electro-Funk" (45 faixas) é a família mais difusa (0,01).
- **Sem família clara:** 27 de 251 faixas (11%) estão marcadas `unclear` no app. Outras 67 (27%) ficam fora do núcleo do HDBSCAN.
- **Re-execução do pipeline hoje** (mesmos parâmetros, seed 42): 13 grupos, 18% de ruído, silhueta 0,43 no espaço UMAP, **DBCV 0,40**.
- **Estabilidade:** com 10 seeds do UMAP, o ARI médio entre execuções é 0,63 (mínimo 0,51) e o número de grupos varia de 9 a 14. O ARI contra as 8 famílias do app é 0,34. As famílias do app vêm de um reagrupamento de outubro (205 faixas), seguido de atualizações incrementais. **Conclusão honesta:** as famílias são úteis para navegar, mas a fronteira exata entre elas depende da seed. Por isso o app herda os nomes entre reagrupamentos e só sugere reagrupar quando muitas faixas ficam sem família clara.

### 3. Quanto a otimização ajuda

As mesmas 32 faixas do set salvo, em ordens diferentes, avaliadas com o critério do resumo do Montador (suave ≤ 0,25 < ok ≤ 0,45 < difícil).

![Transições por ordem](docs/avaliacao/transicoes_set.png)

| Ordem | Suaves | Ok | Difíceis | Custo médio | Trocas bruscas de estilo |
|---|---|---|---|---|---|
| Aleatória (média de 100) | 4,0 | 7,7 | 19,3 | 0,53 (0,48–0,58) | 3,9 |
| Só por BPM | 5 | 9 | 17 | 0,42 | 2 |
| **Ordem salva (o set que montei)** | 12 | 11 | 8 | 0,32 | 1 |
| Otimizar: arco (padrão) | 15 | 12 | 4 | 0,26 | 1 |
| Otimizar: fluxo | 20 | 9 | 2 | 0,21 | 0 |

A otimização reduz as transições difíceis de ~19 (aleatória) e 17 (por BPM) para 2 a 4. A ordem salva, que montei bloco a bloco com o app, tem mais transições difíceis que a do otimizador porque troquei suavidade por narrativa (blocos de funk como picos, fechamento escolhido). **Limite desta métrica:** ela mede o set com a mesma função que o otimizador minimiza. Mostra que a busca funciona, não que o set soa melhor. A validação de verdade foi tocar os sets (ver Lições).

## Lições de produto

- **Transição suave não é set bom.** Meu primeiro warm-up gerado só com tom, BPM e energia tinha transições ótimas e "não fazia sentido": o estilo pulava de cena a cada faixa. Isso criou a camada de estilos e o termo de estilo no custo. As trocas bruscas de estilo caíram de 13 para 1.
- **O usuário define a taxonomia.** O modelo público não tinha as categorias que importam para mim. A solução foi deixar o usuário ensinar com poucos exemplos, e não procurar um modelo melhor.
- **Regras que só aparecem tocando.** Depois de tocar um set, achei ele repetitivo: o mesmo artista aparecia 3 vezes. Daí veio a regra de nunca repetir artista (incluindo remixers e apelidos).
- **Mostrar a incerteza.** Estilos sugeridos aparecem com "?" e cor diferente dos confirmados, e as faixas sem família clara são marcadas. Assim a ferramenta não finge certeza.
- **Segurança com os dados do usuário.** Backup antes de qualquer escrita e o rekordbox fechado. Encontrei e contornei um bug do `pyrekordbox` 0.4.4 em que um "dry run" gravava de verdade.

## Limitações

- Avaliação pequena, com um único anotador e rótulos feitos vendo as sugestões do próprio modelo (viés de ancoragem). Os hiperparâmetros do kNN (top-3, larguras das sigmoides 0,012 e 0,04, similaridade-padrão 0,42) foram ajustados de olho nos mesmos dados, então os números acima tendem a ser otimistas.
- Dez dos 16 estilos têm 0 ou 1 exemplo. "House" funciona como categoria genérica para o que não foi rotulado.
- Os pesos da função de custo são heurísticos, não aprendidos de transições reais.
- As famílias variam com a seed do UMAP (ARI ~0,6 entre execuções).
- Só testado no Windows com rekordbox 6/7. Sem testes automatizados além do `selfTest` JS × Python e dos scripts de avaliação.
- Os scripts que escrevem playlists (`escrever_playlists.py`) **alteram** o `master.db` do rekordbox, sempre com backup e com o rekordbox fechado.

## Como rodar

Requisitos: Windows, rekordbox 6/7 com a biblioteca analisada, [uv](https://docs.astral.sh/uv/), Python 3.12. Na primeira execução são baixados os modelos CLAP, MAEST, Demucs e Whisper (alguns GB).

```powershell
uv sync
uv run python familias.py embed       # embeddings CLAP de cada faixa -> ./chroma
uv run python familias.py cluster     # famílias + momentos -> app/biblioteca.json
uv run python escuta.py               # estilos MAEST, voz e idioma -> escuta.json (~40 s por faixa)
uv run python familias.py serve       # abre o app em http://127.0.0.1:8765
```

No dia a dia, depois de importar músicas novas: `atualizar.bat` (incremental). Para refazer as famílias do zero: `reagrupar.bat`. Para gravar as playlists no rekordbox (com ele fechado; faz backup antes): `uv run python escrever_playlists.py --write`.

Avaliação (depois de gerar os dados acima):

```powershell
uv run python avaliacao/exportar_embeddings.py
uv run --with matplotlib python avaliacao/avaliar_estilos.py
uv run --with matplotlib --with hdbscan python avaliacao/avaliar_familias.py
uv run --with matplotlib python avaliacao/avaliar_transicoes.py
```

Os dados da minha biblioteca (`*.json` gerados, `chroma/`, áudio, banco) não estão no repositório. Os scripts de avaliação gravam só números agregados em `docs/avaliacao/`.

## Stack

- **Python 3.12 com uv:** pyrekordbox, transformers + torch (CLAP, MAEST), Demucs, faster-whisper, librosa, ChromaDB, umap-learn, scikit-learn (HDBSCAN), numpy, `mcp` (servidor MCP).
- **Front-end:** JavaScript puro (ES modules), Web Audio API (player de dois decks), Plotly incluído localmente para funcionar offline.
- **Servidor:** `http.server` da biblioteca padrão. Modo celular na rede local com chave aleatória via QR, que vira um cookie HttpOnly.

## Estrutura

```
familias.py            pipeline: embed, cluster, update, serve
escuta.py              MAEST (estilos + embedding), Demucs + Whisper (voz, idioma)
ordem.py               custo de transição e ordenação (Python)
estilos_modelo.py      modelo de estilos em Python (lê os PRIORS do estilos.js)
escrever_playlists.py  grava pastas de playlists no rekordbox (backup antes)
mix.py                 renderiza o set em um MP3 com crossfades
rekordbox_mcp.py       servidor MCP só leitura
app/                   web app (index.html, app.js, cost.js, estilos.js, player.js)
avaliacao/             scripts de avaliação (leave-one-out, silhueta/DBCV, custo de transição)
docs/                  prints e gráficos da avaliação
```
