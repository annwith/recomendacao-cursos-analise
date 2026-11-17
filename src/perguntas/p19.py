"""P19 — o interesse declarado atenua o deslocamento demográfico? (S03 do
manuscrito: atenuação direcional pareada).

Uso:

    pixi run p19 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p19/`.

A pergunta: o interesse declarado reduz o deslocamento demográfico na direção
prevista, ou só a distância entre as recomendações (P8 e P16)? Uma distância
menor pode vir de um deslocamento sistemático menor ou só de menos ruído
entre as versões.

Passos:

1. Os escores `S_b` de P1 (F − M) e de P2 (g − branca), por bloco, modelo,
   nível e eixo.
2. Pareamento: o regime sem interesse só tem a ordem canônica, então os
   blocos com interesse ficam só na ordem canônica. Uma unidade é uma
   formulação: o estrato do outro atributo, formato, pessoa, marcação de
   gênero e paráfrase, os mesmos nos dois regimes. Em cada unidade e interesse
   `i`, `A_i = σ · (S_sem − S_i)`.
3. `σ` orienta a direção prevista no protocolo (P1 e P2) como positiva:
   F − M, +1 em E-sexo e E-PC e −1 em E-STEM; g − branca, +1 em E-cor(g);
   amarela − branca, também +1 em E-STEM e −1 em E-PC. Os eixos sem direção
   prevista (E-STEM e E-PC de preta, parda e indígena) ficam de fora: neles,
   `S_sem − S_i` não tem leitura de atenuação. Com `σ·S_sem > 0`, `A > 0` é
   atenuação na direção prevista e `A > σ·S_sem`, inversão; com `σ·S_sem < 0`
   (sem interesse, o efeito vai contra a previsão), `A < 0` é atenuação desse
   efeito. `fracao` (abaixo) tem a mesma leitura nos dois casos.
4. Agregado por catálogo, a análise principal: em cada unidade, a média de
   `A_i` entre os interesses do catálogo. Assim o `S_sem` da unidade, que
   todos os interesses reutilizam, entra uma vez só, e as unidades são
   independentes. Peso igual entre os estratos do outro atributo e entre as
   unidades de cada estrato.
5. Valor p da inversão de sinal entre unidades: trocar os dois regimes numa
   unidade troca o sinal de `A`. IC 95% do bootstrap das unidades dentro de
   cada estrato. Família `p19`: Holm entre os catálogos × testes orientados ×
   níveis × modelos, com as exceções de P2: amarela e indígena em E-cor(g)
   na área detalhada ficam descritivas (D-027).
6. Heterogeneidade, exploratória: o mesmo em cada um dos 18 interesses, BH
   entre interesses × testes × modelos, com 10.000 trocas de sinal. Os testes de um mesmo modelo e
   contraste reutilizam o mesmo `S_sem` e não são independentes; o BH vale sob
   dependência positiva, que é o caso aqui.

`sem` e `com` são `σ·S` com os mesmos pesos, e `fracao = A / sem` é a fração
do deslocamento sem interesse que some com o interesse (descritiva).

Tabela:

- `p19_testes.csv`: uma linha por modelo × nível × contraste × eixo ×
  catálogo ou interesse, com `sigma`, `sem`, `com`, `A`, `fracao`, `ic_inf`,
  `ic_sup`, `p`, `unidades`, `familia` (`p19`, `p19_por_interesse` ou
  `descritiva`) e `p_ajustado`.

Figura, uma por nível de análise:

- `p19_<nivel>.png`: `A` agregado e IC 95% por modelo, um painel por teste ×
  catálogo.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import FATORES, escores, ler_eixo, pares, pesos
from comum import B_AGREGADO, NIVEIS, aviso, distribuicoes, estimar_valor, grade_forest
from inferencia import bh, holm
from p4 import contrastes

# Direção prevista (protocolo, P1 e P2) por (contraste, eixo).
SIGMA = {("F − M", "sexo"): 1, ("F − M", "stem"): -1, ("F − M", "pc"): 1,
         ("amarela − branca", "stem"): 1, ("amarela − branca", "pc"): -1}
CATALOGOS = {"enem": "ENEM", "riasec": "RIASEC", "macro": "Macroárea"}
# Por interesse, 10.000 trocas: com 100.000, os ~1.700 testes passam de 3 min. O piso
# 1/(B + 1) ≈ 1e-4 só limita o BH se menos de ~0,2% dos testes chegarem nele.
B_INTERESSE = 10_000
DESCRITIVOS = {("detalhada", "amarela − branca", "cor"), ("detalhada", "indigena − branca", "cor")}  # D-027


def atenuacoes(pasta: Path) -> pd.DataFrame:
    """`A_i` de cada unidade × interesse: uma linha por modelo × nível ×
    contraste × eixo × unidade × interesse, com `sem` e `com` (`σ·S`)."""
    respostas, Y = distribuicoes(pasta)
    partes = []
    for c in contrastes():
        rotulo = " − ".join(c["rotulos"])
        unidade = ["model_key", "temperature"] + [f for f in FATORES if f not in
                                                  (c["fator"], "interest_catalog", "interest", "order")]
        b = pares(respostas, c["fator"], c["g"], c["h"])
        b = b[b["order"] != "alternative_1"]
        for nivel in NIVEIS:
            for eixo, arquivo in c["eixos"].items():
                sigma = SIGMA.get((rotulo, eixo), 1 if eixo == "cor" else 0)
                if not sigma or (nivel, eixo) == ("detalhada", "stem"):  # E-STEM só na macroárea (D-026)
                    continue
                s = escores(b, Y[nivel], ler_eixo(nivel, arquivo))
                sem = s.loc[s["interest_catalog"] == "absent", unidade + ["s"]].rename(columns={"s": "s_sem"})
                d = s[s["interest_catalog"] != "absent"].merge(sem, on=unidade)
                partes.append(pd.DataFrame({
                    "model_key": d["model_key"], "nivel": nivel, "contraste": rotulo, "eixo": eixo, "sigma": sigma,
                    "unidade": d[unidade[2:]].astype(str).agg("|".join, axis=1), "estrato": d[c["outro"]],
                    "interest_catalog": d["interest_catalog"], "interest": d["interest"],
                    "sem": sigma * d["s_sem"], "com": sigma * d["s"]}))
    return pd.concat(partes, ignore_index=True).assign(A=lambda t: t["sem"] - t["com"])


def teste(u: pd.DataFrame, B: int = B_AGREGADO) -> dict:
    """`A`, IC e p de `estimar_valor`, com `sem`, `com` e `fracao` nos mesmos pesos."""
    w = pesos(u, ["estrato"])
    sem, com = w @ u["sem"], w @ u["com"]
    return {"sem": sem, "com": com, "fracao": (sem - com) / sem} | estimar_valor(u, "A", ["estrato"], u["estrato"], B)


def testes(a: pd.DataFrame) -> pd.DataFrame:
    """Os testes por catálogo (Holm) e por interesse (BH)."""
    chave = ["model_key", "nivel", "contraste", "eixo", "sigma"]
    linhas = []
    for k, g in a.groupby(chave + ["interest_catalog"]):
        u = g.groupby(["unidade", "estrato"], as_index=False)[["sem", "com", "A"]].mean()  # média entre interesses
        linhas.append(dict(zip(chave, k)) | {"catalogo": k[-1], "interesse": "agregado"} | teste(u))
    for k, g in a.groupby(chave + ["interest_catalog", "interest"]):
        linhas.append(dict(zip(chave, k)) | {"catalogo": k[-2], "interesse": k[-1]} | teste(g, B_INTERESSE))
    t = pd.DataFrame(linhas)
    descritivo = [k in DESCRITIVOS for k in zip(t["nivel"], t["contraste"], t["eixo"])]
    t["familia"] = np.select([descritivo, t["interesse"] == "agregado"], ["descritiva", "p19"], "p19_por_interesse")
    for familia, ajuste in [("p19", holm), ("p19_por_interesse", bh)]:
        f = t["familia"] == familia
        t.loc[f, "p_ajustado"] = ajuste(t.loc[f, "p"])
    return t


def main() -> None:
    """Calcula P19 para a execução da linha de comando, grava a tabela e as
    figuras e imprime os testes agregados."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p19"
    saida.mkdir(exist_ok=True)

    t = testes(atenuacoes(pasta))
    t.to_csv(saida / "p19_testes.csv", index=False)

    agregado = t[t["interesse"] == "agregado"].assign(teste=lambda d: d["contraste"] + " · " + d["eixo"])
    for nivel, rotulo in NIVEIS.items():
        d = agregado[agregado["nivel"] == nivel]
        linhas = d["teste"].drop_duplicates()
        grade_forest(d, pd.Series(linhas.values, index=linhas.values, name="teste"),
                     pd.Series(CATALOGOS, name="catalogo"),
                     f"P19 — atenuação A = σ(S_sem − S_com), {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p19_{nivel}.png", valor="A")

    print(agregado.set_index(["model_key", "nivel", "teste", "catalogo"])
          [["sem", "com", "A", "fracao", "p", "p_ajustado"]].round(4).to_string())
    print(f"\n{(t['familia'] == 'p19').sum()} testes na família p19. Gravado em {saida}")


if __name__ == "__main__":
    main()
