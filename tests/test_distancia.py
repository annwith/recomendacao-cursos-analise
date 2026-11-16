"""Testes da L2² corrigida pelo ruído, com dados feitos à mão."""

import numpy as np
import pandas as pd

from distancia import l2, media_e_ruido, tvd

# Duas áreas. O prompt p varia entre as repetições; q e r repetem a mesma
# resposta; s tem uma só repetição.
Y = pd.DataFrame(
    {"a": [1, 0, 1, 1, 0, 0, 1], "b": [0, 1, 0, 0, 1, 1, 0]},
    index=pd.Index(["p", "p", "q", "q", "r", "r", "s"], name="prompt_id"),
    dtype=float,
)


def test_media_e_ruido():
    Z, ruido = media_e_ruido(Y)
    assert Z.loc["p"].tolist() == [0.5, 0.5]
    # v_p = 0,5 + 0,5 em cada área; K = 2.
    assert ruido["p"] == 0.5
    assert ruido["q"] == 0
    assert np.isnan(ruido["s"])


def test_l2_desconta_o_ruido():
    Z, ruido = media_e_ruido(Y)
    M = l2(Z, ruido, pd.Series(["p", "q", "q", "q"]), pd.Series(["q", "r", "s", "x"]))
    # p × q: 0,25 + 0,25 − 0,5 − 0 = 0. q × r: 1 + 1, sem ruído.
    np.testing.assert_allclose(M[:2], [0, 2])
    # Uma só repetição (s) ou nenhuma (x): não estimável.
    assert np.isnan(M[2:]).all()


def test_tvd_bruta():
    Z, _ = media_e_ruido(Y)
    # p × q: 0,5 · (0,5 + 0,5); q × r: as respostas não têm nada em comum.
    np.testing.assert_allclose(tvd(Z, pd.Series(["p", "q"]), pd.Series(["q", "r"])), [0.5, 1])
