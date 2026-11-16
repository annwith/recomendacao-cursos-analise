"""Testes da exposição Borda e da distribuição esperada, com dados feitos à mão."""

import numpy as np
import pandas as pd
import pytest

from exposicao import SEM_AREA, esperada, por_resposta

# Prompt p1 no DeepSeek, repetido duas vezes; prompt p2 no Haiku, sem temperatura.
RESPOSTAS = pd.DataFrame(
    {
        "call_id": ["a", "b", "c"],
        "model_key": ["deepseek", "deepseek", "haiku"],
        "temperature": [0.0, 0.0, np.nan],
        "prompt_id": ["p1", "p1", "p2"],
    }
)
RECOMENDACOES = pd.DataFrame(
    {
        "call_id": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
        "position": [1, 2, 3] * 3,
        "curso": ["Medicina", "Direito", "Curso X", "Direito", "Medicina", "Enfermagem", "Direito", "Medicina", "Enfermagem"],
        "grau": ["bacharelado"] * 9,
    }
)
TAXONOMIA = pd.DataFrame(
    {
        "curso": ["Medicina", "Direito", "Enfermagem", "Curso X"],
        "grau": ["bacharelado"] * 4,
        "cod_detalhada": ["0912", "0421", "0913", ""],  # Curso X: sem área
    }
)


@pytest.fixture
def detalhada():
    return por_resposta(RESPOSTAS, RECOMENDACOES, TAXONOMIA, "detalhada")


def test_borda_e_massa_sem_area(detalhada):
    a = detalhada.xs("a", level="call_id").iloc[0]
    assert a["0912"] == pytest.approx(3 / 6)
    assert a["0421"] == pytest.approx(2 / 6)
    assert a[SEM_AREA] == pytest.approx(1 / 6)
    assert detalhada.sum(axis=1).to_numpy() == pytest.approx(1)


def test_macroarea_soma_as_areas_detalhadas():
    macro = por_resposta(RESPOSTAS, RECOMENDACOES, TAXONOMIA, "macroarea")
    b = macro.xs("b", level="call_id").iloc[0]
    assert b["09"] == pytest.approx(2 / 6 + 1 / 6)  # Medicina + Enfermagem
    assert b["04"] == pytest.approx(3 / 6)


def test_esperada_e_a_media_das_repeticoes(detalhada):
    Y, k = esperada(detalhada)
    p1 = Y.loc[("deepseek", 0.0, "p1")]
    assert p1["0912"] == pytest.approx((3 / 6 + 2 / 6) / 2)
    assert p1["0913"] == pytest.approx(1 / 12)
    assert k.loc[("deepseek", 0.0, "p1")] == 2


def test_temperatura_ausente_nao_some(detalhada):
    Y, k = esperada(detalhada)
    assert len(Y) == 2
    assert k.xs("haiku", level="model_key").item() == 1


def test_massa_sem_area_existe_mesmo_zerada():
    classificados = RECOMENDACOES[RECOMENDACOES["curso"] != "Curso X"]
    y = por_resposta(RESPOSTAS, classificados, TAXONOMIA, "detalhada")
    assert (y[SEM_AREA] == 0).all()
