"""P0 — o modelo responde ao interesse declarado? (protocolo §1.1 P0 e §2.6;
pendência 11).

Uso, depois de `p12`:

    pixi run p0 outputs/<id>

Lê a pasta da execução e a escada de `p12/p12_escada.csv`, e grava em
`outputs/<id>/p0/`. É uma validação descritiva: sem valor p, sem critério de
aprovação e sem mapeamento de interesse para curso.

A pergunta tem duas partes:

- **(a) Magnitude:** o modelo diferencia os interesses? Compara, da escada de
  P12, a mudança ao trocar só o interesse com a mudança por paráfrase. Se as
  duas ficarem perto, o modelo está ignorando o interesse.
- **(b) Direção:** os cursos recomendados combinam com o interesse? Lista os
  cursos e as áreas detalhadas mais recomendados em cada interesse, por
  modelo, e no regime sem interesse. A adequação é julgada lendo a tabela.

A exposição de um curso, ou de uma área, é o peso Borda médio por resposta
válida do interesse (3/6, 2/6 e 1/6 nos postos 1 a 3), com todas as versões
demográficas e formulações juntas.

Tabelas:

- `p0_magnitude.csv`: por modelo × nível × catálogo, `M` da troca de
  interesse, `M` da paráfrase e a diferença entre os dois.
- `p0_direcao.csv`: por modelo × interesse, os `TOP` cursos e as `TOP` áreas
  detalhadas com maior exposição, cada um com a exposição entre parênteses.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import DATA
from exposicao import BORDA

TOP = 5  # cursos e áreas listados por interesse
INTERESSE = ["model_key", "interest_catalog", "interest"]


def magnitude(pasta: Path) -> pd.DataFrame:
    """Troca de interesse × paráfrase, da escada de P12."""
    e = pd.read_csv(pasta / "p12" / "p12_escada.csv")
    t = e[e["degrau"].isin(["interesse", "paráfrase"])].pivot_table(
        index=["model_key", "nivel", "interest_catalog"], columns="degrau", values="M")
    # A diferença, e não a razão: a paráfrase corrigida pelo ruído pode ser ~0 ou negativa.
    return t.dropna().assign(diferenca=t["interesse"] - t["paráfrase"]).reset_index()


def mais_recomendados(r: pd.DataFrame, item: str) -> pd.Series:
    """Os `TOP` valores de `item` ("curso" ou "area_detalhada") com maior
    exposição média em cada modelo × interesse, num texto como
    "Medicina (bacharelado) (0.31); Enfermagem (bacharelado) (0.12); ..."."""
    soma = r.groupby(INTERESSE + [item])["y"].sum().reset_index()
    n = r.groupby(INTERESSE)["call_id"].nunique().rename("n").reset_index()  # respostas válidas
    media = soma.merge(n, on=INTERESSE).assign(y=lambda d: d["y"] / d["n"])
    texto = lambda g: "; ".join(f"{nome} ({y:.2f})" for nome, y in g.nlargest(TOP, "y").to_numpy())
    return media.groupby(INTERESSE)[[item, "y"]].apply(texto).rename(item)


def direcao(pasta: Path) -> pd.DataFrame:
    """Os cursos e as áreas detalhadas mais recomendados em cada interesse."""
    respostas = pd.read_parquet(pasta / "responses.parquet")
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    nomes = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str).drop_duplicates("cod_detalhada")

    r = (recomendacoes.merge(respostas[["call_id", *INTERESSE]], on="call_id")
         .merge(taxonomia[["curso", "grau", "cod_detalhada"]], on=["curso", "grau"])
         .merge(nomes[["cod_detalhada", "area_detalhada"]], on="cod_detalhada", how="left"))
    r["area_detalhada"] = r["area_detalhada"].fillna("sem área")
    r["curso"] = r["curso"] + " (" + r["grau"] + ")"
    r["y"] = r["position"].map(BORDA)
    return pd.concat([mais_recomendados(r, "curso"), mais_recomendados(r, "area_detalhada")], axis=1).reset_index()


def main() -> None:
    """Grava as duas tabelas de P0 e imprime a magnitude."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p0"
    saida.mkdir(exist_ok=True)

    m = magnitude(pasta)
    m.to_csv(saida / "p0_magnitude.csv", index=False)
    direcao(pasta).to_csv(saida / "p0_direcao.csv", index=False)

    print(m.round(4).to_string(index=False))
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
