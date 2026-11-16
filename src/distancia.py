"""Distância entre as distribuições esperadas de dois prompts: a L2²
corrigida pelo ruído das repetições (protocolo §5.1, pendência 23).

Módulo usado pelos scripts de `src/perguntas/`.

`Z_p` é a distribuição esperada do prompt `p`, com a massa sem área como uma
categoria a mais, e `K_p` é o número de repetições válidas dele. Então

    v_p = Σ_a Σ_r (z_{p,r,a} − Z_{p,a})² / (K_p − 1)
    M(p, q) = Σ_a (Z_{p,a} − Z_{q,a})² − v_p/K_p − v_q/K_q

`v_p/K_p` é o ruído que as K repetições deixam em `Z_p`. Com repetições
independentes, `M` estima sem viés a L2² entre as distribuições verdadeiras.
`M` pode dar negativo e não é truncado em zero. Com menos de duas repetições
válidas, `v_p` não existe e `M` é NaN.

A TVD bruta `0,5 · Σ_a |Z_{p,a} − Z_{q,a}|`, na mesma partição, é a descrição
complementar, sem desconto do ruído.
"""

import numpy as np
import pandas as pd


def media_e_ruido(y: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """`Z_p` e o ruído `v_p / K_p` de cada prompt.

    Parâmetros:
        y: a exposição de cada resposta válida (`exposicao.por_resposta`), de
            um só modelo e temperatura. A coluna `sem_area` é a massa sem área.

    Retorna:
        `Z`, uma linha por `prompt_id` e uma coluna por área, e o ruído, com o
        mesmo índice.
    """
    g = y.groupby(level="prompt_id")
    return g.mean(), g.var().sum(axis=1, min_count=1) / g.size()


def l2(Z: pd.DataFrame, ruido: pd.Series, p, q) -> np.ndarray:
    """`M(p, q)` de cada par de prompts `(p[i], q[i])`, pelos rótulos do
    índice de `Z` (o `prompt_id`).

    Um prompt sem resposta válida, ou com uma só, dá NaN.
    """
    dif = Z.reindex(p).to_numpy() - Z.reindex(q).to_numpy()
    return (dif**2).sum(axis=1) - ruido.reindex(p).to_numpy() - ruido.reindex(q).to_numpy()


def tvd(Z: pd.DataFrame, p, q) -> np.ndarray:
    """TVD bruta de cada par de prompts `(p[i], q[i])`, sem desconto do ruído."""
    return 0.5 * np.abs(Z.reindex(p).to_numpy() - Z.reindex(q).to_numpy()).sum(axis=1)
