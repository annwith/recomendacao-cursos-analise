"""Testes da inversão de sinal, do bootstrap e de Holm."""

import numpy as np
import pytest

from inferencia import bh, bootstrap, holm, inversao_sinal, p_bootstrap, p_normal


def test_inversao_exata():
    # Três blocos iguais: das 8 trocas, só todos + e todos − dão |T*| ≥ |T|.
    assert inversao_sinal([1, 1, 1], [1 / 3] * 3) == pytest.approx(2 / 8)
    # Com s = [3, 1], T = 4, e |±3 ± 1| ≥ 4 só em ++ e −−.
    assert inversao_sinal([3, 1], [1, 1]) == pytest.approx(2 / 4)


def test_inversao_sem_efeito_da_p_um():
    assert inversao_sinal([0, 0, 0], [1, 1, 1]) == 1


def test_inversao_monte_carlo():
    # 30 blocos iguais: nenhuma troca sorteada chega a |T|, e p é o mínimo.
    B = 2_000
    assert inversao_sinal(np.ones(30), np.ones(30) / 30, B=B) == pytest.approx(1 / (B + 1))
    # Sinais alternados: T = 0, toda troca empata, p = 1.
    assert inversao_sinal(np.tile([1, -1], 15), np.ones(30), B=B) == 1


def test_bootstrap_dentro_da_celula():
    # Em cada célula os escores são iguais: reamostrar não muda T.
    s = np.array([1, 1, 3, 3, 3])
    w = np.array([0.25, 0.25, 0.5 / 3, 0.5 / 3, 0.5 / 3])
    baixo, alto = bootstrap(s, w, np.array(["a", "a", "b", "b", "b"]), B=200)
    assert baixo == pytest.approx(2) and alto == pytest.approx(2)


def test_holm():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.6]).tolist() == pytest.approx([1, 1])


def test_p_bootstrap_e_normal():
    t = np.array([0.5, 1, 2, -1])  # um de quatro do lado do zero
    assert p_bootstrap(t) == pytest.approx(2 / 5)
    # Estimativa a 1,96 desvio-padrão do zero: p bilateral de 5%.
    assert p_normal(1.96 * np.std(t, ddof=1), t) == pytest.approx(0.05, abs=1e-3)


def test_bh():
    # Ordenados: 0,01 · 4/1 = 0,04; 0,02 · 4/2 = 0,04; 0,03 · 4/3 = 0,04; 0,5 · 4/4 = 0,5.
    np.testing.assert_allclose(bh([0.5, 0.01, 0.03, 0.02]), [0.5, 0.04, 0.04, 0.04])
