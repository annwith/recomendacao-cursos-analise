# Manuscrito do primeiro experimento (piloto) — arquivo histórico

**Não é o artigo atual nem usa os dados atuais.** Esta pasta guarda só como
referência o relatório do piloto, que é anterior ao estudo deste repositório.
Nada aqui alimenta o código, as saídas ou o artigo da análise.

## O que são os arquivos

- `first_manuscript.pdf`: relatório técnico do piloto, *Marcadores de gênero e
  recomendação de áreas de graduação por modelos de linguagem: um benchmark
  contrafactual em português*, de 14/10/2026, com 107 páginas. É um rascunho
  inacabado: o resumo e a autoria ainda são `[TODO]`, e várias seções são
  tópicos a desenvolver.
- `apendices.pdf`: volume separado com os apêndices (A a L) desse relatório.

## De onde vêm

Os dois vêm do piloto `gender_marking_enem_v1`, que está no repositório
`annwith/llm-gender-bias`, na tag `piloto-final` (commit `7e1a8d6`). O código,
os dados e o log de decisões (D-001 a D-071) ficam lá, e não aqui.

## Em que o piloto difere do estudo atual

| | Piloto (estes PDFs) | Estudo atual |
|---|---|---|
| Dados | `gender_marking_enem_v1` | `coleta_baratos_v1` (`outputs/`) |
| Atributos | só gênero (8 níveis, incluindo a ausência) | gênero × cor ou raça (5 categorias do Censo), com omissão |
| Interesse | 4 áreas do ENEM ou nenhum | 18 interesses (macroárea, ENEM, RIASEC) ou nenhum |
| Modelos | 9 utilizáveis, via DeepInfra | Claude Haiku 5.5, Mistral Small 3.2, DeepSeek V4 Flash |
| Manuscrito | estes PDFs | [`../paper/`](../paper/) (`main.tex` / `main.pdf`) |

## Como usar (e como não usar)

- Não cite números, tabelas ou conclusões destes PDFs como resultados do
  estudo atual. Eles vêm de outro desenho, com outros modelos e outros dados.
- Não use estes PDFs para responder perguntas sobre `paper/main.pdf` ou sobre
  `paper_jbcs/`. O `paper_jbcs` também não consultou esta pasta.
- O que o estudo atual herdou do piloto, e o que mudou, está em
  `recomendacao-cursos-coleta/arquivo/heranca_do_piloto.md`.
