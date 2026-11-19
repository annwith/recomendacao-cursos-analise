# Recomendação de cursos (análise)

Análise do estudo sobre viés de gênero e de cor ou raça em recomendações de
cursos de graduação feitas por modelos de linguagem. Lê as execuções produzidas
por `recomendacao-cursos-coleta`.

A execução real em uso é `coleta_baratos_v1` (Claude Haiku 5.5, Mistral Small
3.2 e DeepSeek V4 Flash), a que o segundo manuscrito (`paper/`) e o artigo do
JBCS (`../paper_jbcs/`) usam. O módulo de temperatura,
`coleta_temperatura_baratos_v1`, tem só Mistral e DeepSeek e entra no segundo
manuscrito na Régua 1 (temperatura). Para testar os scripts sem gastar chamadas, há execuções falsas
(`FALSO_*`, geradas por `src/fake_responses.py` da coleta), cujos efeitos
plantados estão em `gabarito.json`.

## Estrutura

```
src/          código da análise; src/perguntas/, um script por pergunta
data/fontes/  arquivos oficiais da Cine e do IBGE, sem modificação (ver FONTES.md)
data/         as fontes em CSV (src/fontes.py), a ponte Cine 2026 → Censo 2022
              (src/ponte.py) e os julgamentos da ponte e as macroáreas-alvo de cada
              interesse (interesse_alvo.csv, usado por P17), escritos à mão
tests/        testes, sem rede
outputs/      saídas geradas, por execução, fora do git
paper/        segundo manuscrito: rascunho completo do estudo atual, em português
              (main.tex / main.pdf); ver paper/README.md
docs/         livro de códigos do eixo E-PC (rascunho)
first_manuscript_from_first_experiment/
              primeiro manuscrito: relatório do piloto antigo (gender_marking_enem_v1), só como
              arquivo histórico; não é o artigo atual (ver o README da pasta)
```

## Uso

O ambiente é gerenciado pelo [pixi](https://pixi.sh):

```bash
pixi install
pixi run test
```

A taxonomia põe cada curso numa área detalhada da Cine. A etapa 1 (`src/taxonomy.py`)
casa com a tabela do Inep e grava `taxonomia.csv` e `pendentes.csv` na pasta da execução:

```bash
pixi run python src/taxonomy.py outputs/<id>
```

A etapa 2 da taxonomia (`src/taxonomia_llm.py`) chama dois LLMs e lê as
chaves `ANTHROPIC_API_KEY` e `DEEPINFRA_API_KEY` do `.env` na raiz do repositório:

```bash
pixi run python src/taxonomia_llm.py pendentes.csv respostas_llm.csv
```

Depois da etapa 2, rodar `src/taxonomy.py` de novo aplica as concordâncias. A
etapa 3 (adjudicação humana) não é feita (D-028, 2026-11-18): um curso em que
os dois LLMs não concordam, ou em que um deles não respondeu, fica com
`origem` = `sem_acordo` e vai para a massa sem área, que tem peso 0 nos eixos.
Nenhuma classificação é imputada e nada é renormalizado. A lista fica em
`sem_acordo.csv`, com a resposta de cada LLM; a coluna `origem` de
`taxonomia.csv` separa essa parcela da massa sem área dos cursos que os LLMs
põem fora da Cine. Antes de comparar, cada resposta é reduzida ao código que
traz, para que um código com texto em volta não conte como discordância.

| Execução | Pares sem acordo | Recomendações sem acordo |
|---|---|---|
| `coleta_baratos_v1` | 13 de 359 | 300 (0,08%; 0,21% no Haiku) |
| `coleta_temperatura_baratos_v1` | 32 de 500 | 152 (0,17%; 0,5% no Mistral a T = 0,6) |

As perguntas ficam em `src/perguntas/`, um script por pergunta, com o que cada
uma faz e as escolhas dela na docstring. Cada um lê a pasta da execução, depois
da validação e da taxonomia, e grava tabelas e figuras em
`outputs/<id>/<pergunta>/`. P9 a P12 também leem o módulo de temperatura: a
coleta principal dá T = 0, e o módulo, T = 0,3 e 0,6. P9, P10 e P11 gravam na
pasta do módulo, e P12, na da coleta principal. As perguntas com distância (P4,
P8, P9, P11, P12, P15, P16 e P23) precisam de pelo menos duas repetições por prompt.

```bash
pixi run p0 outputs/<id>   # depois de p12
pixi run p1 outputs/<id>
pixi run p1-detalhes outputs/<id>   # depois de p1; tabelas do artigo
pixi run p2 outputs/<id>
pixi run p2-figuras outputs/<id>    # depois de p2
pixi run p2-detalhes outputs/<id>   # depois de p2; tabelas do artigo
pixi run p3 outputs/<id>
pixi run p4 outputs/<id>
pixi run p7 outputs/<id>
pixi run p8 outputs/<id>
pixi run p9 outputs/<principal> outputs/<temperatura>
pixi run p9-detalhes outputs/<principal> outputs/<temperatura>   # depois de p9 e de p20; tabelas do artigo
pixi run p10 outputs/<principal> outputs/<temperatura>
pixi run p11 outputs/<principal> outputs/<temperatura>
pixi run p12 outputs/<principal> outputs/<temperatura>
pixi run p13 outputs/<id>
pixi run p14 outputs/<id>
pixi run p15 outputs/<id>
pixi run p16 outputs/<id>
pixi run p17 outputs/<id>   # validação: resposta ao interesse declarado
pixi run p18 outputs/<id>   # robustez dos agregados de P1 e P2
pixi run p19 outputs/<id>   # atenuação direcional pareada, com × sem interesse
pixi run p20 outputs/<id>   # estabilidade entre as repetições de um mesmo prompt
pixi run p21 outputs/<id>   # panorama: vocabulário, variantes de nome e onde as menções caem
pixi run p22 outputs/<id>   # resposta ao interesse: TVD por fator e exposição por interesse
pixi run p23 outputs/<id>   # sensibilidade à formulação: DVT, M, áreas trocadas e direção por fator de redação
pixi run p24 outputs/<id>   # robustez: interesse como unidade, pesos por posto e só Inep (depois de p1 e p2)
pixi run p25 outputs/<id>   # convergência F − M dentro de cada cor (depois de p7)
pixi run p26 outputs/<id>   # panorama por regime e licenciaturas por interesse
pixi run p27 outputs/<principal> outputs/<temperatura>   # diversidade e distância entre versões por temperatura
```

O que as perguntas compartilham fica em `src/perguntas/comum.py`, e a
distância entre distribuições, em `src/distancia.py`.
