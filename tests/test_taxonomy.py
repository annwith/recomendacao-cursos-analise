"""Testes da etapa 1 da taxonomia, sobre a tabela do Inep de `data/`."""

import pandas as pd
import pytest

import taxonomy


@pytest.fixture(scope="module")
def inep():
    return pd.read_csv(taxonomy.DATA / "inep_correspondencia.csv", dtype=str)


def recomendacoes(*cursos):
    return pd.DataFrame(cursos, columns=["curso", "grau"])


def test_inep_casa_denominacao_e_grau_ignorando_maiusculas_e_espacos(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Medicina", "bacharelado"), (" direito ", "Bacharelado"), ("Gastronomia", "tecnológico")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
    )
    assert dict(zip(tabela["curso"], tabela["cod_detalhada"])) == {"Medicina": "0912", " direito ": "0421", "Gastronomia": "1013"}
    assert (tabela["origem"] == "inep").all()


def test_o_grau_decide_a_area(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Matemática", "licenciatura"), ("Matemática", "bacharelado")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
    )
    assert dict(zip(tabela["grau"], tabela["cod_detalhada"])) == {"licenciatura": "0114", "bacharelado": "0541"}


def test_o_que_o_inep_nao_casa_vem_da_tabela_manual_ou_fica_pendente(inep):
    manual = pd.DataFrame(
        [("Economia", "bacharelado", "0311", "teste"), ("Medicina", "bacharelado", "9999", "não deve valer")],
        columns=["curso", "grau", "cod_detalhada", "justificativa"],
    )
    tabela = taxonomy.classificar(
        recomendacoes(("Economia", "bacharelado"), ("Medicna", "bacharelado"), ("Medicina", "bacharelado"), ("Medicina", "bacharelado")),
        inep,
        manual,
    ).set_index("curso")
    assert tabela.loc["Economia", ["cod_detalhada", "origem"]].tolist() == ["0311", "manual"]
    assert tabela.loc["Medicna", ["cod_detalhada", "origem"]].tolist() == ["", "pendente"]
    assert tabela.loc["Medicina", ["cod_detalhada", "origem", "n"]].tolist() == ["0912", "inep", 2]
