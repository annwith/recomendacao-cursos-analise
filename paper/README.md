# Segundo manuscrito

Rascunho completo do estudo atual (`coleta_baratos_v1`), em português e em
LaTeX, organizado como o primeiro manuscrito: panorama, validação, as duas réguas
(Régua 1, repetição e temperatura; Régua 2, reescrita do perfil) e as perguntas
Q1–Q8 sobre os efeitos. Resultados de perguntas novas entram
primeiro aqui. É a fonte dos resultados do artigo do JBCS
(`../../paper_jbcs/`), que é onde o texto para submissão está sendo escrito. O primeiro manuscrito é o do piloto,
em `../first_manuscript_from_first_experiment/`.

```
main.tex          preâmbulo e ordem das seções
secoes/           uma seção por arquivo
referencias.bib   bibliografia (conferir antes de submeter)
tabelas.py        gera tabelas/*.tex a partir das saídas das perguntas
tabelas/          tabelas geradas; não editar à mão
```

As figuras são lidas direto de `../outputs/coleta_baratos_v1/` e, na Régua 1 (temperatura), de
`../outputs/coleta_temperatura_baratos_v1/` (ver
`\graphicspath` em `main.tex`), que fica fora do git. Para atualizar os
números, rode as perguntas (incluindo `p1-detalhes`, `p2-figuras`, `p2-detalhes` e
`p3-detalhes` e `p23`), depois as tabelas, e compile:

```bash
# na raiz do repositório de análise; a segunda pasta, a do módulo de
# temperatura, dá as tabelas da temperatura (depois de p9 a p12 e de p9-detalhes)
pixi run python paper/tabelas.py outputs/coleta_baratos_v1 outputs/coleta_temperatura_baratos_v1

cd paper
latexmk -pdf main.tex
```

Os números escritos no texto não são gerados: ao mudar a execução (por
exemplo, ao entrar um modelo novo), confira-os contra as tabelas. Pendências
do texto aparecem em vermelho no PDF (comando `\todo`).
