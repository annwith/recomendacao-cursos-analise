# Recomendação de cursos (análise)

Análise do estudo sobre viés de gênero e de cor ou raça em recomendações de
cursos de graduação feitas por modelos de linguagem. Lê as execuções produzidas
por `recomendacao-cursos-coleta`.

Enquanto a coleta real não acontece, a análise roda sobre execuções falsas
(`FALSO_*`, geradas por `src/fake_responses.py` da coleta), cujos efeitos
plantados estão em `gabarito.json`.

## Estrutura

```
src/          código da análise
data/fontes/  arquivos oficiais da Cine e do IBGE, sem modificação (ver FONTES.md)
data/         as fontes em CSV (src/fontes.py), a ponte Cine 2026 → Censo 2022
              (src/ponte.py) e os julgamentos da ponte, escritos à mão
tests/        testes, sem rede
outputs/      saídas geradas, por execução, fora do git
```

## Uso

O ambiente é gerenciado pelo [pixi](https://pixi.sh):

```bash
pixi install
pixi run test
```
