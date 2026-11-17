# Artigo

Rascunho do artigo, em LaTeX.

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
