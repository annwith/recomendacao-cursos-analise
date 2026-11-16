"""Testes dos blocos, do escore `S_b` e dos pesos, com dados feitos à mão."""

import numpy as np
import pandas as pd
import pytest

from blocos import FATORES, escores, pares, pesos

# Quatro prompts: F e M × branca e preta, com os outros fatores iguais.
PROMPTS = pd.DataFrame(
    {
        "prompt_id": ["fb", "mb", "fp", "mp"],
        "gender": ["female", "male", "female", "male"],
        "race_color": ["white", "white", "black", "black"],
    }
).assign(**{f: "x" for f in FATORES if f not in ("gender", "race_color")})


def test_pares_casam_os_outros_fatores():
    b = pares(PROMPTS, "gender", "female", "male").set_index("race_color")
    assert len(b) == 2
    assert b.loc["white", ["prompt_id_g", "prompt_id_h"]].tolist() == ["fb", "mb"]
    assert b.loc["black", ["prompt_id_g", "prompt_id_h"]].tolist() == ["fp", "mp"]


def test_escore_e_a_diferenca_das_projecoes():
    # Duas áreas com pesos +1 e −1; a massa sem área tem peso 0.
    indice = pd.MultiIndex.from_product(
        [["deepseek", "haiku"], [np.nan], ["fb", "mb", "fp", "mp"]],
        names=["model_key", "temperature", "prompt_id"],
    )
    Y = pd.DataFrame(
        {"A": [0.6, 0.2, 0.5, 0.5] * 2, "B": [0.2, 0.6, 0.5, 0.5] * 2, "sem_area": [0.2, 0.2, 0, 0] * 2},
        index=indice,
    )
    w = pd.Series({"A": 1.0, "B": -1.0})
    s = escores(pares(PROMPTS, "gender", "female", "male"), Y, w).set_index(["model_key", "race_color"])["s"]
    assert len(s) == 4  # 2 blocos × 2 modelos, com a temperatura NaN
    assert s.loc[("haiku", "white")] == pytest.approx((0.6 - 0.2) - (0.2 - 0.6))
    assert s.loc[("deepseek", "black")] == pytest.approx(0)


def test_pesos_iguais_em_cada_nivel():
    # enem: 1 interesse com 1 bloco; riasec: 2 interesses, com 2 blocos e 1 bloco.
    s = pd.DataFrame(
        {
            "interest_catalog": ["enem", "riasec", "riasec", "riasec"],
            "interest": ["mat", "real", "real", "soc"],
            "race_color": ["white"] * 4,
        }
    )
    w = pesos(s, ["interest_catalog", "interest", "race_color"])
    assert w.tolist() == pytest.approx([1 / 2, 1 / 8, 1 / 8, 1 / 4])
