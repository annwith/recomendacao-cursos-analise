"""Detalhes de P19 para a figura do artigo: o contraste F − M em cada regime,
com o sinal original. Descritivo, sem valor p.

Uso:

    pixi run p19-detalhes outputs/<id>

Lê a mesma pasta que `p19.py` e grava `outputs/<id>/p19/p19_contrastes.csv`.

P19 testa a atenuação `A = σ · (S_sem − S_com)`, e o IC dele é o da
diferença entre os regimes. A figura mostra os contrastes de cada regime,
e cada um precisa do seu próprio IC. As unidades são as de
`p19.atenuacoes`: as 90 formulações de cada modelo na ordem canônica,
presentes nos dois regimes. Em cada unidade:

- sem interesse: `S_sem`;
- catálogo (ENEM, RIASEC, temas): a média de `S_i` entre os interesses do
  catálogo, como no agregado de P19.

Os pesos e o IC são os de `p19.teste`: peso igual entre os estratos de cor
(com a omissão) e entre as unidades de cada estrato; IC 95% percentil de
10.000 réplicas do bootstrap das unidades dentro de cada estrato
(`inferencia.bootstrap`, mesma semente). O sinal é o original (`σ` desfeito):
F − M negativo em E-STEM quer dizer menos STEM para o perfil feminino. Com
estes valores, `σ · (sem interesse − catálogo)` reproduz o `A` de P19.

Tabela `p19_contrastes.csv`: uma linha por modelo × nível × eixo × regime
(`absent`, `enem`, `riasec`, `macro`), com `S`, `ic_inf`, `ic_sup` e
`unidades`, na escala de proporção (× 100 para p.p. ou pontos da escala).
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import pesos
from inferencia import bootstrap
from p19 import atenuacoes


def contraste(u: pd.DataFrame, s: pd.Series) -> dict:
    """`S` ponderado, IC 95% do bootstrap dentro dos estratos e unidades."""
    w = pesos(u, ["estrato"])
    ic_inf, ic_sup = bootstrap(s, w, u["estrato"])
    return {"S": w @ s, "ic_inf": ic_inf, "ic_sup": ic_sup, "unidades": len(u)}


def contrastes(a: pd.DataFrame) -> pd.DataFrame:
    """Os contrastes F − M sem interesse e com cada catálogo, por modelo ×
    nível × eixo."""
    a = a[a["contraste"] == "F − M"]
    chave = ["model_key", "nivel", "eixo"]
    linhas = []
    for k, g in a.groupby(chave):
        sigma = g["sigma"].iloc[0]  # `sem` e `com` vêm como σ·S; σ = ±1 desfaz
        u = g.groupby(["interest_catalog", "unidade", "estrato"], as_index=False)[["sem", "com"]].mean()
        sem = u.drop_duplicates("unidade")  # S_sem é o mesmo em todos os catálogos
        linhas.append(dict(zip(chave, k)) | {"regime": "absent"} | contraste(sem, sigma * sem["sem"]))
        for catalogo, c in u.groupby("interest_catalog"):
            linhas.append(dict(zip(chave, k)) | {"regime": catalogo} | contraste(c, sigma * c["com"]))
    return pd.DataFrame(linhas)


def main() -> None:
    """Grava a tabela da execução da linha de comando e a imprime em p.p."""
    pasta = Path(sys.argv[1])
    t = contrastes(atenuacoes(pasta))
    t.to_csv(pasta / "p19" / "p19_contrastes.csv", index=False)
    p = t.assign(**{c: 100 * t[c] for c in ["S", "ic_inf", "ic_sup"]})
    print(p.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
