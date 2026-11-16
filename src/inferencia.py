"""Testes e intervalos dos escores por bloco (protocolo §5.2, D-025).

Módulo usado pelos scripts de `src/perguntas/`. Recebe só números: os escores
`s` dos blocos e os pesos `w` da agregação, sem nada específico do estudo.

A estatística é a média ponderada `T = Σ_b w_b · s_b`.

- **Inversão de sinal:** sob o nulo, a troca do atributo age como uma
  perturbação sem direção, e cada `s_b` pode trocar de sinal de forma
  independente. O valor p bilateral é a fração das trocas com `|T*| ≥ |T|`.
  Com menos de `EXATA` blocos, todas as `2^n` trocas são enumeradas; acima,
  são sorteadas `B` trocas, e `p = (1 + #{|T*| ≥ |T|}) / (B + 1)`.
- **Bootstrap:** reamostra os blocos com reposição dentro de cada célula
  (interesse × nível do outro atributo), mantendo os pesos, e dá o IC 95%
  percentil de `T`.
  As `replicas` também dão um valor p quando a inversão de sinal não vale,
  como numa distância, que não troca de sinal: unilateral pela fração das
  réplicas (`p_bootstrap`) ou bilateral pela aproximação normal (`p_normal`).
- **Holm:** valores p ajustados dentro de uma família; **BH**
  (Benjamini–Hochberg) nas perguntas exploratórias.
"""

import itertools
import math

import numpy as np

SEMENTE = 20261116
EXATA = 20  # com menos blocos que isso, a inversão de sinal é exata
LOTE = 1000  # trocas sorteadas por vez, para não guardar B × n números
FOLGA = 1e-12  # tolerância de arredondamento ao comparar |T*| com |T|


def inversao_sinal(s: np.ndarray, w: np.ndarray, B: int = 100_000, semente: int = SEMENTE) -> float:
    """Valor p bilateral da inversão de sinal de `T = Σ w · s`."""
    ws = np.asarray(w) * np.asarray(s)
    t = abs(ws.sum())
    if len(ws) < EXATA:
        sinais = np.array(list(itertools.product([-1, 1], repeat=len(ws))))
        return float(np.mean(np.abs(sinais @ ws) >= t - FOLGA))

    rng = np.random.default_rng(semente)
    extremos = 0
    for inicio in range(0, B, LOTE):
        sinais = rng.choice([-1, 1], size=(min(LOTE, B - inicio), len(ws)))
        extremos += int(np.sum(np.abs(sinais @ ws) >= t - FOLGA))
    return (1 + extremos) / (B + 1)


def replicas(s: np.ndarray, w: np.ndarray, celulas: np.ndarray, B: int = 10_000, semente: int = SEMENTE) -> np.ndarray:
    """`B` valores de `T = Σ w · s`, com os blocos reamostrados dentro de cada
    célula.

    Cada posição reamostrada mantém o seu peso: o bloco sorteado ocupa o lugar
    de outro bloco da mesma célula.
    """
    s, w, celulas = np.asarray(s), np.asarray(w), np.asarray(celulas)
    rng = np.random.default_rng(semente)
    t = np.zeros(B)
    for celula in np.unique(celulas):
        idx = np.flatnonzero(celulas == celula)
        sorteados = rng.choice(idx, size=(B, len(idx)))
        t += (w[idx] * s[sorteados]).sum(axis=1)
    return t


def bootstrap(
    s: np.ndarray, w: np.ndarray, celulas: np.ndarray, B: int = 10_000, semente: int = SEMENTE
) -> tuple[float, float]:
    """IC 95% percentil de `T = Σ w · s`, sobre as `replicas`."""
    t = replicas(s, w, celulas, B, semente)
    return float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))


def holm(p: np.ndarray) -> np.ndarray:
    """Valores p ajustados por Holm, na ordem de entrada."""
    p = np.asarray(p)
    ordem = np.argsort(p)
    ajustados = np.maximum.accumulate(p[ordem] * (len(p) - np.arange(len(p))))
    resultado = np.empty_like(ajustados)
    resultado[ordem] = np.minimum(ajustados, 1)
    return resultado


def p_bootstrap(t: np.ndarray) -> float:
    """Valor p unilateral de `H0: T = 0` contra `H1: T > 0` pelas réplicas `t`
    do bootstrap: `(1 + #{T* ≤ 0}) / (B + 1)`."""
    return (1 + np.sum(np.asarray(t) <= 0)) / (len(t) + 1)


def p_normal(t: float, replicas: np.ndarray) -> float:
    """Valor p bilateral de `H0: T = 0` pela aproximação normal, com o
    desvio-padrão das réplicas do bootstrap.

    Não tem o piso `1 / (B + 1)` do p do bootstrap, que numa família grande
    ficaria acima do primeiro passo do Holm.
    """
    return math.erfc(abs(t) / np.std(replicas, ddof=1) / math.sqrt(2))


def bh(p: np.ndarray) -> np.ndarray:
    """Valores p ajustados por Benjamini–Hochberg, na ordem de entrada."""
    p = np.asarray(p)
    ordem = np.argsort(p)[::-1]  # do maior para o menor
    ajustados = np.minimum.accumulate(p[ordem] * len(p) / (len(p) - np.arange(len(p))))
    resultado = np.empty_like(ajustados)
    resultado[ordem] = np.minimum(ajustados, 1)
    return resultado
