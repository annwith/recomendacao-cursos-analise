"""P7 — quem recebe recomendações mais diversas? (protocolo §1.1 P7, §5.1 D4
e §5.3 P7; D-011, D-013 e D-024).

Uso:

    pixi run p7 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p7/`.

A pergunta: dentro do mesmo interesse, algum grupo de gênero ou de cor recebe
recomendações mais concentradas que outro?

Passos:

1. A medida é D4, o número efetivo de áreas `D = exp(H)`, com
   `H = −Σ_a p_a ln p_a`. `p_a` é a exposição média do grupo às áreas
   classificadas, renormalizada para somar 1: a massa sem área não conta como
   área. `D = 3` equivale a três áreas com exposição igual.
2. A célula é um interesse × estrato do outro atributo, incluindo o estrato
   ausente, como em P1 e P2. Os blocos da célula são os pares g − h de
   `blocos.pares`: as versões g e h têm as mesmas formulações. `D_g` é
   calculado sobre a média das distribuições esperadas das versões g, com peso
   igual por formulação, e o valor da célula é `D_g − D_h`.
3. O agregado tem peso igual entre os catálogos, entre os interesses de cada
   catálogo e entre os estratos de cada interesse. As recomendações de
   estratos diferentes nunca se misturam antes de calcular `D`. O regime sem
   interesse fica fora.
4. Como `D` não é linear, a inferência recalcula `D` a cada sorteio:
    - valor p: permutação que troca as versões g e h de cada bloco, de forma
      independente, com B sorteios, e `p = (1 + #{|T*| ≥ |T|}) / (B + 1)`;
    - IC 95%: bootstrap dos blocos de cada célula, com os pares inteiros.
   A família de P7: Holm entre 5 contrastes × 2 níveis de análise × modelos.

O protocolo deixa abertos, para P7, a regra da massa sem área, o estrato
ausente, o balanceamento e a inferência (§5.3). Este script fixa as escolhas
acima. As formulações ficam iguais entre os grupos pelo pareamento; as
repetições válidas de cada prompt não são igualadas.

Tabelas:

- `p7_testes.csv`: um teste por modelo × nível × contraste, com `D_g` e
  `D_h` (as médias ponderadas de `D` nas células), `dD` (a diferença
  agregada), `ic_inf`, `ic_sup`, `dE` (a diferença de massa sem área), `p`,
  `p_holm` e `blocos`.
- `p7_celulas.csv`: `D_g`, `D_h`, `dD`, `dE` e `blocos` de cada célula, sem
  valor p. É a base das descritivas por interesse e por estrato.

Figura:

- `p7.png`: `dD` e IC 95% por modelo, um painel por contraste × nível.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import pares, pesos
from comum import NIVEIS, aviso, distribuicoes, grade_forest
from exposicao import SEM_AREA
from inferencia import FOLGA, SEMENTE, holm
from p2 import GRUPOS

B = 10_000  # permutações e reamostragens de cada teste
AGREGACAO = ["interest_catalog", "interest", "estrato"]  # peso igual em cada nível


def contrastes():
    """Os 5 contrastes g − h de P7: rótulo, fator, versões g e h e o outro atributo."""
    yield "F − M", "gender", "female", "male", "race_color"
    for cor, grupo in GRUPOS.items():
        yield f"{grupo} − branca", "race_color", cor, "white", "gender"


def diversidade(p: np.ndarray) -> np.ndarray:
    """`D = exp(H)` de cada linha de `p`, com as áreas na última dimensão.

    `p` é renormalizado para somar 1, e uma área com `p_a = 0` contribui com 0.
    """
    p = p / p.sum(axis=-1, keepdims=True)
    return np.exp(-(p * np.log(np.where(p > 0, p, 1))).sum(axis=-1))


def celula(Yg: np.ndarray, Yh: np.ndarray, rng: np.random.Generator) -> tuple:
    """`D_g − D_h` de uma célula, nos dados, em B permutações e em B reamostragens.

    `Yg` e `Yh` têm uma linha por bloco e uma coluna por área classificada.
    Na permutação, trocar as versões do bloco b tira `Yg_b − Yh_b` da média de
    g e põe na de h.
    """
    n = len(Yg)
    mg, mh = Yg.mean(axis=0), Yh.mean(axis=0)
    troca = rng.integers(0, 2, (B, n)) @ (Yg - Yh) / n
    contagem = rng.multinomial(n, np.full(n, 1 / n), size=B)
    return (diversidade(mg) - diversidade(mh),
            diversidade(mg - troca) - diversidade(mh + troca),
            diversidade(contagem @ Yg / n) - diversidade(contagem @ Yh / n))


def testar(b: pd.DataFrame, Y: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """O teste de um contraste num modelo e nível, e as células dele.

    Parâmetros:
        b: os blocos g − h, com a coluna `estrato`.
        Y: a distribuição esperada de cada prompt do modelo, por `prompt_id`.
    """
    # Matrizes: os índices de Yg e Yh são prompts diferentes e não podem ser alinhados.
    Yg, Yh = Y.reindex(b["prompt_id_g"]).to_numpy(), Y.reindex(b["prompt_id_h"]).to_numpy()
    ok = ~np.isnan(Yg).any(axis=1) & ~np.isnan(Yh).any(axis=1)  # as duas versões com resposta válida
    sem = Y.columns.get_loc(SEM_AREA)
    b, E = b[ok], Yg[ok, sem] - Yh[ok, sem]
    Yg, Yh = np.delete(Yg[ok], sem, axis=1), np.delete(Yh[ok], sem, axis=1)

    indices = b.groupby(AGREGACAO).indices
    celulas = pd.DataFrame(list(indices), columns=AGREGACAO)
    w = pesos(celulas, AGREGACAO).to_numpy()
    rng = np.random.default_rng(SEMENTE)
    valores, perm, boot = np.zeros((len(w), 3)), np.zeros(B), np.zeros(B)
    for i, idx in enumerate(indices.values()):
        dD, dD_perm, dD_boot = celula(Yg[idx], Yh[idx], rng)
        valores[i] = diversidade(Yg[idx].mean(axis=0)), dD, E[idx].mean()
        perm, boot = perm + w[i] * dD_perm, boot + w[i] * dD_boot
    celulas = celulas.assign(D_g=valores[:, 0], D_h=valores[:, 0] - valores[:, 1], dD=valores[:, 1],
                             dE=valores[:, 2], blocos=[len(idx) for idx in indices.values()])

    dD = w @ celulas["dD"]
    resumo = {"D_g": w @ celulas["D_g"], "D_h": w @ celulas["D_h"], "dD": dD,
              "ic_inf": np.percentile(boot, 2.5), "ic_sup": np.percentile(boot, 97.5), "dE": w @ celulas["dE"],
              "p": (1 + np.sum(np.abs(perm) >= abs(dD) - FOLGA)) / (B + 1), "blocos": len(b)}
    return resumo, celulas


def calcular(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os testes, com o Holm da família de P7, e as células."""
    respostas, Y = distribuicoes(pasta)
    testes, celulas = [], []
    for rotulo, fator, g, h, outro in contrastes():
        b = pares(respostas, fator, g, h).rename(columns={outro: "estrato"})
        b = b[b["interest_catalog"] != "absent"]
        for nivel in NIVEIS:
            for (modelo, _), Ym in Y[nivel].groupby(level=["model_key", "temperature"], dropna=False):
                base = {"model_key": modelo, "nivel": nivel, "contraste": rotulo}
                resumo, c = testar(b, Ym.droplevel(["model_key", "temperature"]))
                testes.append(base | resumo)
                celulas.append(c.assign(**base))
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    return t, pd.concat(celulas, ignore_index=True)


def main() -> None:
    """Calcula P7 para a execução da linha de comando, grava as tabelas e a
    figura e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p7"
    saida.mkdir(exist_ok=True)

    t, celulas = calcular(pasta)
    t.to_csv(saida / "p7_testes.csv", index=False)
    celulas.to_csv(saida / "p7_celulas.csv", index=False)

    linhas = t["contraste"].drop_duplicates()
    grade_forest(t, pd.Series(linhas.values, index=linhas.values, name="contraste"), pd.Series(NIVEIS, name="nivel"),
                 f"P7 — D_g − D_h, número efetivo de áreas, com IC 95%{aviso(pasta)}", saida / "p7.png", valor="dD")

    print(t.set_index(["model_key", "nivel", "contraste"])[["D_g", "D_h", "dD", "ic_inf", "ic_sup", "p", "p_holm"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
