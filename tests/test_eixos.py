"""Testes dos eixos (D-018, D-019), sobre os CSVs de `data/`."""

import pandas as pd
import pytest

import eixos

DATA = eixos.DATA
EIXOS = ["sexo"] + [f"cor_{g}" for g in eixos.GRUPOS] + [f"part_{g}" for g in eixos.CORES] + ["stem", "pc"]


@pytest.fixture(scope="module")
def ibge():
    return pd.read_csv(DATA / "ibge_10065.csv", dtype={"cod_area": str})


@pytest.fixture(scope="module")
def epc():
    return eixos.ler_epc()


@pytest.fixture(scope="module")
def macro(ibge, epc):
    estrutura = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)
    return eixos.eixos_macroarea(estrutura, ibge, epc)


@pytest.fixture(scope="module")
def detalhada(ibge, epc, macro):
    ponte = pd.read_csv(DATA / "ponte_cine2026_ibge2022.csv", dtype={"cod_2026": str, "cod_ibge": str})
    return eixos.eixos_detalhada(ponte, ibge, epc, macro)


def valor(tabela, eixo, cod, coluna="x"):
    return tabela[(tabela["eixo"] == eixo) & (tabela["cod_area"] == cod)][coluna].item()


def test_tipos_das_areas(macro, detalhada):
    for tabela in (macro, detalhada):
        assert sorted(tabela["eixo"].unique()) == sorted(EIXOS)
    tipos = lambda t: t.drop_duplicates("cod_area")["tipo"].value_counts().to_dict()
    assert tipos(macro) == {"propria": 10, "sem_valor": 1}
    assert tipos(detalhada) == {"propria": 84, "residual": 11, "sem_valor": 1}


def test_toda_area_com_valor_tem_x(macro, detalhada):
    # centrar() troca NaN por 0, o que esconderia uma divisão 0/0.
    for tabela in (macro, detalhada):
        assert tabela.loc[tabela["tipo"] != "sem_valor", "x"].notna().all()


def test_pesos_somam_zero_nas_areas_proprias(macro, detalhada):
    # O centro é a média simples das áreas próprias, eixo a eixo.
    for tabela, peso in [(macro, "w"), (detalhada, "w"), (detalhada, "w_sens")]:
        somas = tabela[tabela["tipo"] == "propria"].groupby("eixo")[peso].sum()
        assert somas.abs().max() < 1e-12


def test_sem_valor_tem_peso_zero(macro, detalhada):
    assert (macro.loc[macro["cod_area"] == "00", "w"] == 0).all()
    assert (detalhada.loc[detalhada["cod_area"] == "0011", ["w", "w_sens"]] == 0).all().all()


def test_residuais_recebem_o_valor_da_macroarea(macro, detalhada):
    residuais = detalhada[detalhada["tipo"] == "residual"]
    x_macro = macro.set_index(["eixo", "cod_area"])["x"]
    chaves = zip(residuais["eixo"], residuais["cod_area"].str[:2])
    assert residuais["x"].tolist() == [x_macro[k] for k in chaves]


def test_definicao_dos_eixos(ibge, detalhada):
    # A 0613 soma 0613 a 0616 do Censo antes de dividir.
    c = eixos.contagens(ibge).loc[["0613", "0614", "0615", "0616"]].sum()
    assert valor(detalhada, "sexo", "0613") == c["mulheres"] / c["formados"]
    assert valor(detalhada, "cor_preta", "0613") == c["preta"] / (c["preta"] + c["branca"])
    assert valor(detalhada, "part_preta", "0613") == c["preta"] / c[eixos.CORES].sum()


def test_sensibilidade_troca_so_as_areas_pequenas(macro, detalhada):
    com_valor = detalhada.dropna(subset=["x"])  # NaN != NaN na 0011
    trocadas = com_valor[com_valor["x"] != com_valor["x_sens"]]
    pequenas = detalhada[(detalhada["tipo"] == "propria") & (detalhada["contagem"] < eixos.LIMIAR)]
    assert set(zip(trocadas["eixo"], trocadas["cod_area"])) <= set(zip(pequenas["eixo"], pequenas["cod_area"]))
    assert set(trocadas.loc[trocadas["eixo"] == "sexo", "cod_area"]) == {"0288", "0888", "1088"}
    x_macro = macro.set_index(["eixo", "cod_area"])["x"]
    assert trocadas["x_sens"].tolist() == [x_macro[k] for k in zip(trocadas["eixo"], trocadas["cod_area"].str[:2])]


def test_stem(macro, detalhada):
    # 27 das 84 áreas próprias e 3 das 10 macroáreas são STEM.
    for tabela, centro in [(macro, 3 / 10), (detalhada, 27 / 84)]:
        t = tabela[(tabela["eixo"] == "stem") & (tabela["tipo"] != "sem_valor")]
        assert ((t["x"] == 1) == t["cod_area"].str[:2].isin(["05", "06", "07"])).all()
        assert (t["x"] - t["w"]).round(12).unique().tolist() == [round(centro, 12)]
    stem = detalhada[detalhada["eixo"] == "stem"]
    assert stem["w_sens"].tolist() == stem["w"].tolist()


def test_pc(epc, macro, detalhada):
    pc = detalhada[detalhada["eixo"] == "pc"].set_index("cod_area")
    # As áreas codificadas são exatamente as 84 próprias, com o valor do CSV.
    assert set(epc.index) == set(pc.index[pc["tipo"] == "propria"])
    assert pc.loc[epc.index, "x"].tolist() == epc.tolist()
    # A macroárea é a média simples das áreas detalhadas codificadas.
    pc_macro = macro[macro["eixo"] == "pc"].set_index("cod_area")["x"]
    assert pc_macro["09"] == epc[epc.index.str[:2] == "09"].mean()
    assert pd.isna(pc_macro["00"])
    assert pc["w_sens"].tolist() == pc["w"].tolist()
