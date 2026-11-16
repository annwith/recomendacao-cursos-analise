"""Testes da ponte entre a Cine 2026 e a Tabela 10065, sobre os CSVs de `data/`."""

import pandas as pd
import pytest

import ponte

DATA = ponte.DATA


@pytest.fixture(scope="module")
def estrutura():
    return pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)


@pytest.fixture(scope="module")
def ibge():
    return pd.read_csv(DATA / "ibge_10065.csv", dtype={"cod_area": str})


@pytest.fixture(scope="module")
def julgamentos():
    tabela = pd.read_csv(DATA / "ponte_julgamentos.csv", dtype=str, keep_default_na=False)
    return tabela.assign(regra=tabela["regra"].astype(int))


@pytest.fixture(scope="module")
def tabela_ponte(estrutura, ibge, julgamentos):
    return ponte.construir_ponte(estrutura, ibge, julgamentos)


def test_toda_area_de_2026_esta_na_ponte(tabela_ponte, estrutura):
    assert set(tabela_ponte["cod_2026"]) == set(estrutura["cod_detalhada"])
    por_regra = tabela_ponte.drop_duplicates("cod_2026")["regra"].value_counts().to_dict()
    assert por_regra == {1: 72, 2: 1, 4: 11, 5: 12}


def test_nenhuma_area_detalhada_do_censo_fica_de_fora(tabela_ponte, ibge):
    # Só ficam de fora "Não sabe" e "Graduação superior mal especificada".
    detalhadas = set(ibge.loc[ibge["nivel"] == "detalhada", "cod_area"])
    assert detalhadas - set(tabela_ponte["cod_ibge"]) == {"1111", "1121"}


def test_julgamentos_usam_codigos_que_existem(julgamentos, estrutura, ibge):
    assert set(julgamentos["cod_2026"]) <= set(estrutura["cod_detalhada"])
    assert set(julgamentos["cod_ibge"]) - {""} <= set(ibge["cod_area"])


def test_regra_4_aponta_para_a_area_geral(tabela_ponte, estrutura):
    macroarea = dict(zip(estrutura["cod_detalhada"], estrutura["cod_geral"]))
    regra_4 = tabela_ponte[tabela_ponte["regra"] == 4]
    assert (regra_4["cod_ibge"] == regra_4["cod_2026"].map(macroarea)).all()


def test_computacao_soma_quatro_areas_do_censo(tabela_ponte):
    # D-010: 0613 a 0616 do Censo viram a 0613 de 2026, que tem outro rótulo.
    computacao = tabela_ponte[tabela_ponte["cod_2026"] == "0613"]
    assert computacao["cod_ibge"].tolist() == ["0613", "0614", "0615", "0616"]
    assert (computacao["regra"] == 2).all()
