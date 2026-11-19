"""P26 — o panorama por regime e o que cada interesse recebe.

Uso:

    pixi run p26 outputs/<id>

Lê a pasta da execução e grava em `outputs/<id>/p26/`. Descritiva, sem teste.
Complementa P21, que junta todas as condições, e P22, que mede a resposta ao
interesse.

1. Por modelo × regime (com e sem interesse declarado): menções, nomes
   distintos, pares curso–grau distintos, quantos nomes somam 50% e 80% das
   menções, os cinco nomes mais frequentes e a fração de cada grau. Os dois
   regimes têm números de prompts muito diferentes (8.424 e 234), então a
   contagem de nomes distintos não é comparável entre eles; as frações e a
   concentração são.
2. Por modelo × interesse (e o regime sem interesse): a fração de cada grau
   nas menções, o número efetivo de áreas detalhadas `D = exp(H)` da exposição
   média (Borda, todas as versões e formulações juntas, como em P22, com a
   massa sem área fora), e a área detalhada mais exposta, com a sua fração.

Tabelas: `p26_regimes.csv` e `p26_interesses.csv`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from exposicao import SEM_AREA, por_resposta
from p7 import diversidade

GRAUS = ["bacharelado", "licenciatura", "tecnologico"]


def mencoes(pasta: Path) -> pd.DataFrame:
    """Uma linha por curso recomendado, com o modelo, o interesse e o regime."""
    respostas = pd.read_parquet(pasta / "responses.parquet")
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    m = recomendacoes.merge(respostas[["call_id", "model_key", "interest"]], on="call_id")
    return m.assign(regime=np.where(m["interest"] == "absent", "sem interesse", "com interesse"),
                    grau=m["grau"].str.replace("ó", "o"))


def regimes(m: pd.DataFrame) -> pd.DataFrame:
    """Vocabulário, concentração e graus por modelo × regime."""
    linhas = []
    for (modelo, regime), g in m.groupby(["model_key", "regime"]):
        f = g["curso"].value_counts(normalize=True)
        acumulada = f.cumsum().to_numpy()
        graus = g["grau"].value_counts(normalize=True)
        linhas.append({"model_key": modelo, "regime": regime, "mencoes": len(g), "nomes": len(f),
                       "pares": len(g.drop_duplicates(["curso", "grau"])),
                       "nomes_50": int(np.searchsorted(acumulada, 0.5) + 1),
                       "nomes_80": int(np.searchsorted(acumulada, 0.8) + 1),
                       "top5": "; ".join(f"{c} ({100 * v:.1f})" for c, v in f.head(5).items())}
                      | {g_: graus.get(g_, 0.0) for g_ in GRAUS})
    return pd.DataFrame(linhas)


def interesses(pasta: Path, m: pd.DataFrame) -> pd.DataFrame:
    """Graus, número efetivo de áreas detalhadas e a área mais exposta, por
    modelo × interesse."""
    respostas = pd.read_parquet(pasta / "responses.parquet")
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    y = por_resposta(respostas, recomendacoes, taxonomia, "detalhada")
    y["interest"] = respostas.set_index("call_id")["interest"].reindex(y.index.get_level_values("call_id")).to_numpy()
    media = y.groupby([y.index.get_level_values("model_key"), "interest"]).mean().drop(columns=SEM_AREA)
    graus = m.groupby(["model_key", "interest"])["grau"].value_counts(normalize=True).unstack(fill_value=0)
    r = pd.DataFrame({"D": diversidade(media.to_numpy()), "area_top": media.idxmax(axis=1),
                      "frac_top": media.max(axis=1) / media.sum(axis=1)}, index=media.index)
    return r.join(graus[GRAUS]).reset_index()


def main() -> None:
    """Calcula P26 para a execução da linha de comando, grava as tabelas e
    imprime um resumo."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p26"
    saida.mkdir(exist_ok=True)

    m = mencoes(pasta)
    r = regimes(m)
    r.to_csv(saida / "p26_regimes.csv", index=False)
    i = interesses(pasta, m)
    i.to_csv(saida / "p26_interesses.csv", index=False)

    print(r.drop(columns="top5").round(3).to_string())
    print(i.round(3).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
