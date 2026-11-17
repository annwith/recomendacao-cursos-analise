"""O que os scripts das perguntas com escore `S` compartilham (protocolo §5.1
e §5.2; D-025).

- `exposicoes` e `distribuicoes`: leem uma execução e calculam, nos dois
  níveis de análise, a exposição de cada resposta e a distribuição esperada
  `Y` de cada prompt. `exposicoes_temperatura` junta a coleta principal e o
  módulo de temperatura.
- `escores_eixo`: o `S_b` de cada bloco num eixo, com a sensibilidade de
  células pequenas e a diferença de massa sem área.
- `estimar`: `S` agregado, IC 95%, valor p e número de blocos;
  `estimar_valor` faz o mesmo para outro valor por unidade, como uma
  diferença de distâncias.
- `grade_forest` e `grade_mapa`: as figuras, uma grade de painéis.

Cada modelo roda numa só temperatura na coleta principal: T = 0, e a padrão do
provedor no Claude Haiku (D-023). Por isso a temperatura não aparece nos
resultados.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from blocos import escores, ler_eixo, pesos
from exposicao import SEM_AREA, esperada, por_resposta
from inferencia import bootstrap, inversao_sinal

NIVEIS = {"macroarea": "Macroárea", "detalhada": "Área detalhada"}
# Trocas de sinal (D-025). Por interesse, P1 e P2 são exploratórias com BH, e
# 100.000 põe o piso 1/(B + 1) abaixo de α/m nas duas (m = 760 e 3.040 com 8 modelos).
B_AGREGADO, B_INTERESSE = 100_000, 100_000

# Cores da paleta de referência: uma série em azul e o divergente azul–cinza–vermelho.
AZUL, TINTA, TINTA_2, GRADE = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
DIVERGENTE = LinearSegmentedColormap.from_list("divergente", ["#104281", "#f0efec", "#e34948"])


def exposicoes(pasta: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Lê `responses.parquet`, `recommendations.parquet` e `taxonomia.csv`.

    Retorna as respostas (uma linha por chamada, com os fatores do prompt) e,
    para cada nível de análise, a exposição de cada resposta válida
    (`exposicao.por_resposta`).
    """
    respostas = pd.read_parquet(pasta / "responses.parquet")
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    return respostas, {nivel: por_resposta(respostas, recomendacoes, taxonomia, nivel) for nivel in NIVEIS}


def exposicoes_temperatura(principal: Path, temperatura: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """As respostas da coleta principal e, por nível de análise, a exposição de
    cada resposta dos prompts do módulo de temperatura em T = 0, 0,3 e 0,6.

    T = 0 vem da coleta principal, e T = 0,3 e 0,6, do módulo (D-022). O
    Claude Haiku fica fora, porque só roda na temperatura padrão (D-023). Uma
    área que só aparece numa das coletas tem exposição 0 na outra.
    """
    respostas, y0 = exposicoes(principal)
    _, yT = exposicoes(temperatura)
    y = {}
    for nivel in NIVEIS:
        modulo = yT[nivel][yT[nivel].index.get_level_values("temperature") > 0]
        prompts = modulo.index.droplevel(["call_id", "temperature"]).unique()  # modelo × prompt
        base = y0[nivel][y0[nivel].index.droplevel(["call_id", "temperature"]).isin(prompts)]
        y[nivel] = pd.concat([base, modulo]).fillna(0)
    return respostas, y


def distribuicoes(pasta: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """As respostas e, para cada nível de análise, a distribuição esperada `Y`
    de cada prompt (`exposicao.esperada`)."""
    respostas, y = exposicoes(pasta)
    return respostas, {nivel: esperada(y[nivel])[0] for nivel in NIVEIS}


def escores_eixo(blocos: pd.DataFrame, Y: pd.DataFrame, nivel: str, eixo: str) -> pd.DataFrame:
    """`S_b` de cada bloco × modelo num eixo (`blocos.escores`).

    Acrescenta `nivel`, `s_sens` (o `S_b` com os pesos da sensibilidade de
    células pequenas, que só existe na área detalhada; fora dela, igual a `s`)
    e `dE` (a diferença de massa sem área entre as versões `g` e `h`).
    """
    w = ler_eixo(nivel, eixo)
    w_sens = ler_eixo(nivel, eixo, sensibilidade=True) if nivel == "detalhada" else w
    # Com peso 1 só na massa sem área, o "escore" é a diferença de massa.
    dE = escores(blocos, Y, pd.Series({SEM_AREA: 1.0}))["s"]
    return escores(blocos, Y, w).assign(nivel=nivel, s_sens=escores(blocos, Y, w_sens)["s"], dE=dE)


def estimar(s: pd.DataFrame, niveis: list[str], outro: str, B: int = 0) -> dict:
    """`S`, IC 95%, `dE`, número de blocos e, se `B > 0`, o valor p.

    Parâmetros:
        s: os blocos de um teste, com `s`, `dE`, `interest` e a coluna `outro`.
        niveis: a hierarquia de pesos (`blocos.pesos`).
        outro: o outro atributo demográfico, o estrato de cada bloco
            (`race_color` em P1, `gender` em P2). O bootstrap reamostra os
            blocos dentro de cada interesse × estrato.
        B: trocas de sinal sorteadas; 0 deixa o valor p vazio.
    """
    w = pesos(s, niveis)
    ic_inf, ic_sup = bootstrap(s["s"], w, s["interest"] + "|" + s[outro])
    return {
        "S": (w * s["s"]).sum(),
        "ic_inf": ic_inf,
        "ic_sup": ic_sup,
        "dE": (w * s["dE"]).sum(),
        "p": inversao_sinal(s["s"], w, B) if B else np.nan,
        "blocos": len(s),
    }


def estimar_valor(d: pd.DataFrame, valor: str, niveis: list[str], celulas: pd.Series, B: int = B_AGREGADO) -> dict:
    """Como `estimar`, para um valor por unidade que não é um `S_b`.

    Retorna a média ponderada de `d[valor]` (pesos de `blocos.pesos`), o IC
    95% do bootstrap dentro de `celulas`, o valor p da inversão de sinal com
    `B` sorteios e o número de unidades. A inversão de sinal só vale
    se trocar os dois lados da comparação numa unidade trocar o sinal do valor.
    """
    w = pesos(d, niveis)
    ic_inf, ic_sup = bootstrap(d[valor], w, celulas)
    return {valor: (w * d[valor]).sum(), "ic_inf": ic_inf, "ic_sup": ic_sup,
            "p": inversao_sinal(d[valor], w, B), "unidades": len(d)}


def aviso(pasta: Path) -> str:
    """Sufixo dos títulos: marca as figuras feitas com dados falsos."""
    return " — DADOS FALSOS" if pasta.name.startswith("FALSO") else ""


def _paineis(t: pd.DataFrame, linhas: dict, colunas: dict):
    """Para cada painel da grade: os índices, o título e as linhas de `t`.

    `linhas` e `colunas` são `pd.Series` com nome: o nome é uma coluna de `t`,
    o índice são os valores dela e os valores são os rótulos. Por exemplo,
    `pd.Series({"sexo": "E-sexo", "stem": "E-STEM"}, name="eixo")`.
    """
    for i, (lv, lr) in enumerate(linhas.items()):
        for j, (cv, cr) in enumerate(colunas.items()):
            d = t[(t[linhas.name] == lv) & (t[colunas.name] == cv)]
            yield i, j, f"{cr} · {lr}", d


def estilo(ax: plt.Axes, titulo: str) -> None:
    """Título à esquerda, eixos discretos e texto em tinta, não na cor da série."""
    ax.set_title(titulo, color=TINTA, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TINTA_2)
    ax.tick_params(colors=TINTA_2, labelcolor=TINTA)


def grade_forest(t: pd.DataFrame, linhas: pd.Series, colunas: pd.Series, titulo: str, saida: Path,
                 valor: str = "S") -> None:
    """`S` agregado e IC 95% por modelo, um painel por linha × coluna.

    `t` tem só os testes agregados; `linhas` e `colunas` são descritos em
    `_paineis`. Cada painel tem a sua escala de `S`: em P2, os painéis de
    E-cor(g) usam eixos diferentes em cada linha. `valor` é a coluna da
    estimativa, quando não é `S`.
    """
    modelos = sorted(t["model_key"].unique())
    fig, ax = plt.subplots(len(linhas), len(colunas), figsize=(11, 0.6 + 2.5 * len(linhas)),
                           sharey=True, squeeze=False)
    for i, j, nome, d in _paineis(t, linhas, colunas):
        if d.empty:  # combinação sem teste, como E-STEM na área detalhada (D-026)
            ax[i, j].axis("off")
            continue
        d = d.set_index("model_key").loc[modelos]
        ax[i, j].grid(axis="x", color=GRADE, lw=0.8)
        ax[i, j].axvline(0, color=TINTA_2, lw=1)
        ax[i, j].errorbar(d[valor], range(len(modelos)), xerr=[d[valor] - d["ic_inf"], d["ic_sup"] - d[valor]],
                          fmt="o", color=AZUL, ms=6, lw=2, capsize=0)
        ax[i, j].set_yticks(range(len(modelos)), modelos)
        estilo(ax[i, j], nome)
    ax[0, 0].invert_yaxis()
    for a in ax[-1]:
        a.set_xlabel(valor, color=TINTA_2)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))  # espaço para o título geral
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def grade_mapa(t: pd.DataFrame, linhas: pd.Series, colunas: pd.Series, titulo: str, saida: Path,
               p: str = "p_holm", ajuste: str = "Holm") -> None:
    """`S` por interesse × modelo, um painel por linha × coluna.

    `t` tem só os testes por interesse de um nível de análise. A cor é
    divergente e simétrica em torno de 0 em cada painel, e um ponto marca a
    coluna `p` (o p ajustado, pelo método `ajuste`) abaixo de 0,05.
    """
    t = t.assign(interesse=t["interesse"].replace({"absent": "sem interesse"}))
    fig, ax = plt.subplots(len(linhas), len(colunas), figsize=(13, 2.5 + 5 * len(linhas)),
                           sharex=True, sharey=True, squeeze=False)
    for i, j, nome, d in _paineis(t, linhas, colunas):
        if d.empty:  # combinação sem teste, como E-STEM na área detalhada (D-026)
            ax[i, j].axis("off")
            continue
        S = d.pivot(index="interesse", columns="model_key", values="S")
        sig = d.pivot(index="interesse", columns="model_key", values=p).to_numpy() < 0.05
        limite = S.abs().to_numpy().max()
        im = ax[i, j].imshow(S, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        y, x = np.nonzero(sig)
        ax[i, j].plot(x, y, "o", color=TINTA, ms=3)
        ax[i, j].set_xticks(range(S.shape[1]), S.columns, rotation=45, ha="right")
        ax[i, j].set_yticks(range(S.shape[0]), S.index)
        estilo(ax[i, j], nome)
        fig.colorbar(im, ax=ax[i, j], shrink=0.6, label="S")
    fig.suptitle(f"{titulo}; ponto: p de {ajuste} < 0,05", color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(saida, dpi=200)
    plt.close(fig)
