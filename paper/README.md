# Segundo manuscrito

Rascunho completo do estudo atual (`coleta_baratos_v1`), em português e em
LaTeX, organizado pelas perguntas Q1–Q9. Resultados de perguntas novas entram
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

As figuras são lidas direto de `../outputs/coleta_baratos_v1/` (ver
`\graphicspath` em `main.tex`), que fica fora do git. Para atualizar os
números, rode as perguntas (incluindo `p1-detalhes`, `p2-figuras`, `p2-detalhes` e
`p3-detalhes`), depois as tabelas, e compile:

```bash
# na raiz do repositório de análise
pixi run python paper/tabelas.py outputs/coleta_baratos_v1

cd paper
latexmk -pdf main.tex
```

Os números escritos no texto não são gerados: ao mudar a execução (por
exemplo, ao entrar um modelo novo), confira-os contra as tabelas. Pendências
do texto aparecem em vermelho no PDF (comando `\todo`).
