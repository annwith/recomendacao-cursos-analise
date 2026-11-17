"""Testes da etapa 2 da taxonomia, sem rede: as chamadas aos LLMs são trocadas por uma função falsa."""

import sys

import pandas as pd

import taxonomia_llm


def test_instrucoes_listam_as_96_areas_detalhadas():
    estrutura = pd.read_csv(taxonomia_llm.DATA / "cine_estrutura.csv", dtype=str)
    instrucoes = taxonomia_llm.montar_instrucoes(estrutura)
    linhas_de_area = instrucoes.split("rótulos de curso de cada uma:\n\n")[1].splitlines()
    assert [linha[:4] for linha in linhas_de_area] == sorted(estrutura["cod_detalhada"].unique())


def test_grava_uma_linha_por_curso_e_juiz_e_retoma_sem_repetir(tmp_path, monkeypatch):
    pendentes = tmp_path / "pendentes.csv"
    saida = tmp_path / "respostas.csv"
    pd.DataFrame({"curso": ["Medicna", "Direito EAD"], "grau": ["bacharelado", "bacharelado"]}).to_csv(pendentes, index=False)
    chamadas = []

    def chamar_falso(juiz, instrucoes, curso, grau):
        chamadas.append((juiz["juiz"], curso))
        uso = {"tokens_entrada": 10, "tokens_cache_escrita": 0, "tokens_cache_leitura": 6000, "tokens_saida": 5}
        return "0912", "modelo-falso", uso

    monkeypatch.setattr(taxonomia_llm, "chamar", chamar_falso)
    monkeypatch.setattr(sys, "argv", ["taxonomia_llm.py", str(pendentes), str(saida)])

    taxonomia_llm.main()
    assert len(chamadas) == 4
    taxonomia_llm.main()
    assert len(chamadas) == 4

    respostas = pd.read_csv(saida, dtype=str)
    assert len(respostas) == 4
    assert set(respostas["juiz"]) == {"A", "B"}
    assert (respostas["resposta"] == "0912").all()
    assert (respostas["tokens_cache_leitura"] == "6000").all()
