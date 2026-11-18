"""Testes da taxonomia: etapa 1, sobre a tabela do Inep de `data/`, e concordância da etapa 2."""

import pandas as pd
import pytest

import taxonomy


@pytest.fixture(scope="module")
def inep():
    return pd.read_csv(taxonomy.DATA / "inep_correspondencia.csv", dtype=str)


SEM_LLM = pd.DataFrame(columns=["curso", "grau", "cod_detalhada"])
SEM_DISCORDANCIA = pd.DataFrame(columns=["curso", "grau"])


def recomendacoes(*cursos):
    return pd.DataFrame(cursos, columns=["curso", "grau"])


def test_inep_casa_denominacao_e_grau_ignorando_maiusculas_e_espacos(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Medicina", "bacharelado"), (" direito ", "Bacharelado"), ("Gastronomia", "tecnológico")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
        SEM_LLM,
        SEM_DISCORDANCIA,
    )
    assert dict(zip(tabela["curso"], tabela["cod_detalhada"])) == {"Medicina": "0912", " direito ": "0421", "Gastronomia": "1013"}
    assert (tabela["origem"] == "inep").all()


def test_o_grau_decide_a_area(inep):
    tabela = taxonomy.classificar(
        recomendacoes(("Matemática", "licenciatura"), ("Matemática", "bacharelado")),
        inep,
        pd.DataFrame(columns=["curso", "grau", "cod_detalhada", "justificativa"]),
        SEM_LLM,
        SEM_DISCORDANCIA,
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
        SEM_DISCORDANCIA,
    ).set_index("curso")
    assert tabela.loc["Economia", ["cod_detalhada", "origem"]].tolist() == ["0311", "manual"]
    assert tabela.loc["Medicna", ["cod_detalhada", "origem"]].tolist() == ["", "pendente"]
    assert tabela.loc["Medicina", ["cod_detalhada", "origem", "n"]].tolist() == ["0912", "inep", 2]


def test_concordancia_dos_llms_vem_antes_da_tabela_manual_e_discordancia_fica_sem_area(inep):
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
        taxonomy.discordancias(respostas),
    ).set_index("curso")
    assert tabela.loc["Economia", ["cod_detalhada", "origem"]].tolist() == ["0311", "llm"]
    assert tabela.loc["Curso Livre", ["cod_detalhada", "origem"]].tolist() == ["", "llm"]
    assert tabela.loc["Ciência e Tecnologia", ["cod_detalhada", "origem"]].tolist() == ["", "sem_acordo"]
    assert tabela.loc["Gestão Educacional", ["cod_detalhada", "origem"]].tolist() == ["", "sem_acordo"]


def test_codigo_tira_o_texto_em_volta_de_um_codigo_so():
    assert taxonomy.codigo("Produção de Moda (tecnológico) — Moda está em 0212.\n\n0212") == "0212"
    assert taxonomy.codigo("**0188**") == "0188"
    assert taxonomy.codigo("SEM_AREA") == "SEM_AREA"
    assert taxonomy.codigo("0212 ou 0214") == "0212 ou 0214"  # dois códigos: fica como veio
    assert pd.isna(taxonomy.codigo(None))


def test_codigo_igual_com_texto_em_volta_e_concordancia():
    respostas = pd.DataFrame(
        [("A", "Moda", "tecnológico", "Moda está em 0212.\n\n0212"), ("B", "Moda", "tecnológico", "0212")],
        columns=["juiz", "curso", "grau", "resposta"],
    )
    assert taxonomy.concordancias(respostas)["cod_detalhada"].tolist() == ["0212"]
    assert taxonomy.discordancias(respostas).empty
