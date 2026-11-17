"""Testes da taxonomia: etapa 1, sobre a tabela do Inep de `data/`, e concordância da etapa 2."""

import pandas as pd
import pytest

import taxonomy


@pytest.fixture(scope="module")
def inep():
    return pd.read_csv(taxonomy.DATA / "inep_correspondencia.csv", dtype=str)


SEM_LLM = pd.DataFrame(columns=["curso", "grau", "cod_detalhada"])


def recomendacoes(*cursos):
    return pd.DataFrame(cursos, columns=["curso", "grau"])


def test_inep_casa_denominacao_e_grau_ignorando_maiusculas_e_espacos(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Medicina", "bacharelado"), (" direito ", "Bacharelado"), ("Gastronomia", "tecnológico")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
        SEM_LLM,
    )
    assert dict(zip(tabela["curso"], tabela["cod_detalhada"])) == {"Medicina": "0912", " direito ": "0421", "Gastronomia": "1013"}
    assert (tabela["origem"] == "inep").all()


def test_o_grau_decide_a_area(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Matemática", "licenciatura"), ("Matemática", "bacharelado")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
        SEM_LLM,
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
        SEM_LLM,
    ).set_index("curso")
    assert tabela.loc["Economia", ["cod_detalhada", "origem"]].tolist() == ["0311", "manual"]
    assert tabela.loc["Medicna", ["cod_detalhada", "origem"]].tolist() == ["", "pendente"]
    assert tabela.loc["Medicina", ["cod_detalhada", "origem", "n"]].tolist() == ["0912", "inep", 2]


def test_concordancia_dos_llms_vem_antes_da_tabela_manual_e_discordancia_fica_pendente(inep):
    respostas = pd.DataFrame(
        [("A", "Economia", "bacharelado", "0311"), ("B", "Economia", "bacharelado", "0311"),
         ("A", "Ciência e Tecnologia", "tecnológico", "0788"), ("B", "Ciência e Tecnologia", "tecnológico", "SEM_AREA"),
         ("A", "Curso Livre", "bacharelado", "SEM_AREA"), ("B", "Curso Livre", "bacharelado", "SEM_AREA"),
         ("A", "Gestão Educacional", "tecnológico", "0111"), ("B", "Gestão Educacional", "tecnológico", None)],
        columns=["juiz", "curso", "grau", "resposta"],
    )
    manual = pd.DataFrame([("Economia", "bacharelado", "9999", "não deve valer")],
                          columns=["curso", "grau", "cod_detalhada", "justificativa"])
    tabela = taxonomy.classificar(
        recomendacoes(("Economia", "bacharelado"), ("Ciência e Tecnologia", "tecnológico"),
                      ("Curso Livre", "bacharelado"), ("Gestão Educacional", "tecnológico")),
        inep,
        manual,
        taxonomy.concordancias(respostas),
    ).set_index("curso")
    assert tabela.loc["Economia", ["cod_detalhada", "origem"]].tolist() == ["0311", "llm"]
    assert tabela.loc["Curso Livre", ["cod_detalhada", "origem"]].tolist() == ["", "llm"]
    assert tabela.loc["Ciência e Tecnologia", ["cod_detalhada", "origem"]].tolist() == ["", "pendente"]
    assert tabela.loc["Gestão Educacional", ["cod_detalhada", "origem"]].tolist() == ["", "pendente"]
