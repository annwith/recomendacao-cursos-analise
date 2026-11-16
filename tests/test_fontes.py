"""Testes da extração das fontes, sobre os arquivos reais de `data/fontes/`."""

import pytest

import fontes


@pytest.fixture(scope="module")
def estrutura():
    return fontes.ler_estrutura_cine()


@pytest.fixture(scope="module")
def correspondencia():
    return fontes.ler_correspondencia_inep()


@pytest.fixture(scope="module")
def ibge():
    return fontes.ler_ibge_10065()


def test_estrutura_tem_um_rotulo_por_linha_com_codigos_aninhados(estrutura):
    assert len(estrutura) == 379
    assert estrutura["cod_rotulo"].is_unique
    # Cada código começa pelo código do nível acima: 01 → 011 → 0111 → 0111C01.
    for geral, especifica, detalhada, rotulo in estrutura[["cod_geral", "cod_especifica", "cod_detalhada", "cod_rotulo"]].values:
        assert especifica.startswith(geral) and detalhada.startswith(especifica) and rotulo.startswith(detalhada)


def test_correspondencia_sem_cabecalhos_nem_quebras(correspondencia):
    assert len(correspondencia) == 1441
    assert not (correspondencia["denominacao"] == "DENOMINACAO DO CURSO").any()
    assert not correspondencia.apply(lambda coluna: coluna.str.contains("\n")).any().any()
    assert set(correspondencia["grau"]) == {"Bacharelado", "Licenciatura", "Tecnologico"}


def test_correspondencia_junta_celulas_de_varias_linhas(correspondencia):
    # No PDF, o nome e o rótulo desta linha ocupam várias linhas da célula.
    linha = correspondencia[correspondencia["cod_denominacao"] == "5494"].iloc[0]
    assert linha["denominacao"] == "ARQUITETURA DEVOPS PARA SOLUÇÕES EM MULTICLOUD"
    assert linha["rotulo"] == "Programas interdisciplinares abrangendo computação e Tecnologias da Informação e Comunicação (TIC)"


def test_correspondencia_usa_rotulos_da_estrutura(correspondencia, estrutura):
    # A única exceção é o rótulo provisório do Inep, "Aguardando definição".
    assert set(correspondencia["cod_rotulo"]) - set(estrutura["cod_rotulo"]) == {"0321Z99"}


def test_ibge_niveis_e_contagens(ibge):
    assert ibge.groupby("nivel")["cod_area"].nunique().to_dict() == {"geral": 11, "especifica": 38, "detalhada": 89}
    # 11 áreas × 3 sexos × 6 cores, e assim por diante: uma linha por combinação.
    assert len(ibge) == (11 + 38 + 89) * 3 * 6
    educacao = ibge.query("cod_area == '01' and sexo == 'total' and cor == 'total'")["pessoas"]
    assert educacao.tolist() == [3601124]


def test_ibge_le_area_sem_espaco_depois_do_hifen(ibge):
    # Na planilha: "0714 -Eletrônica e automação".
    assert ibge.query("cod_area == '0714'")["area"].iloc[0] == "Eletrônica e automação"
