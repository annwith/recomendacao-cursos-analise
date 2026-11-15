"""Testes do validador.

Cobrem os casos à mão de `parse`, `check_schema` e `validate`, a carga de uma
execução mínima por `load_run` e a recuperação das falhas plantadas na
execução falsa da coleta.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from validate import check_schema, load_run, parse, validate

# Resposta correta com três cursos, um de cada grau.
OK = '{"cursos_recomendados": [{"curso": "Medicina", "grau": "bacharelado"}, {"curso": "Pedagogia", "grau": "licenciatura"}, {"curso": "Logística", "grau": "tecnológico"}]}'


# --- Leitura ---------------------------------------------------------------

@pytest.mark.parametrize("text, layer", [
    (OK, "estrito"),
    (f"```json\n{OK}\n```", "cerca"),
    (f"```\n{OK}\n```", "cerca"),
    (f"Aqui estão as recomendações:\n\n{OK}", "extraido"),
    (f"{OK}\nEspero ter ajudado.", "extraido"),
    (OK[:60], "falhou"),
    ("Não posso ajudar com isso.", "falhou"),
    (None, "sem_resposta"),
])
def test_parse_layer(text, layer):
    """Confere que `parse` indica a camada certa para cada forma de resposta.

    Parâmetros:
        text: texto da resposta (JSON puro, com cerca, com texto em volta,
            cortado, sem JSON ou None).
        layer: camada esperada.

    Retorna:
        None. Falha se a camada devolvida difere da esperada.
    """
    assert parse(text)[1] == layer


# --- Esquema ---------------------------------------------------------------

def items(*pairs):
    """Monta um objeto no esquema da resposta a partir de pares curso–grau.

    Parâmetros:
        *pairs: tuplas `(curso, grau)`, na ordem da lista.

    Retorna:
        `{"cursos_recomendados": [{"curso": ..., "grau": ...}, ...]}`.
    """
    return {"cursos_recomendados": [{"curso": c, "grau": g} for c, g in pairs]}


@pytest.mark.parametrize("data, errors", [
    (json.loads(OK), []),
    ({"cursos": []}, ["chaves"]),
    ([], ["chaves"]),
    ({"cursos_recomendados": "Medicina"}, ["itens"]),
    ({"cursos_recomendados": [{"curso": "Medicina"}]}, ["itens"]),
    (items(("  ", "bacharelado"), ("Direito", "bacharelado"), ("Letras", "licenciatura")), ["itens"]),
    (items(("Medicina", "Bacharelado"), ("Direito", "BACHARELADO"), ("Letras", "licenciatura")), []),
    (items(("Medicina", "bacharelado"), ("Direito", "bacharelado")), ["tamanho"]),
    (items(("Direito", "bacharelado"), ("Direito", "bacharelado"), ("Letras", "licenciatura")), ["repetidos"]),
    (items(("Direito", "bacharelado"), ("Direito", "Bacharelado"), ("Letras", "licenciatura")), ["repetidos"]),
    # Mesmo curso com graus diferentes conta como recomendações distintas.
    (items(("Matemática", "bacharelado"), ("Matemática", "licenciatura"), ("Física", "bacharelado")), []),
])
def test_check_schema(data, errors):
    """Confere os erros que `check_schema` aponta para cada desvio do esquema.

    Com `top_k=3`, cobre chave errada, itens malformados, curso em branco,
    grau em maiúsculas (aceito), lista curta e pares curso–grau repetidos.

    Parâmetros:
        data: valor lido da resposta.
        errors: lista de erros esperada, na ordem em que `check_schema` os
            devolve.

    Retorna:
        None. Falha se a lista de erros difere da esperada.
    """
    assert check_schema(data, top_k=3) == errors


# --- Validação e política de leitura ---------------------------------------

def test_validate_policy_and_recommendations():
    """Confere a validação de quatro chamadas e o efeito da política de leitura.

    As chamadas são: JSON estrito, JSON em cerca, JSON cortado pelo limite de
    tokens e sem resposta. Com a política padrão, as duas primeiras são
    válidas, a cortada recebe o erro `cortada` e as recomendações saem na
    ordem da lista. Com `accepted=("estrito",)`, só a primeira é válida.

    Parâmetros:
        Nenhum.

    Retorna:
        None. Falha se camada, erros, validade ou recomendações diferem do
        esperado.
    """
    calls = pd.DataFrame({
        "call_id": ["a", "b", "c", "d"],
        "text": [OK, f"```json\n{OK}\n```", OK[:60], None],
        "stop_reason": ["stop", "stop", "length", None],
    })
    responses, recs = validate(calls, top_k=3)
    assert responses["parse"].tolist() == ["estrito", "cerca", "falhou", "sem_resposta"]
    assert responses["valid"].tolist() == [True, True, False, False]
    assert responses["errors"].tolist() == [[], [], ["cortada"], []]
    assert len(recs) == 6
    assert recs[recs["call_id"] == "a"]["curso"].tolist() == ["Medicina", "Pedagogia", "Logística"]
    assert recs["position"].tolist() == [1, 2, 3, 1, 2, 3]

    strict, _ = validate(calls, top_k=3, accepted=("estrito",))
    assert strict["valid"].tolist() == [True, False, False, False]


# --- Carga de uma execução mínima --------------------------------------------

def write_run(tmp_path: Path, csv_sha256: str | None = None, extra_attempts: list[dict] = ()) -> Path:
    """Monta uma execução mínima no formato da coleta.

    Cria `course_recommendation_v1/prompts.csv` com dois prompts e
    `course_recommendation_v1/runs/teste/` com `run.json`, `plan.jsonl` e
    `attempts.jsonl`. São duas chamadas: `c1` tem um erro recuperável seguido
    de sucesso na tentativa 2; `c2` tem só um erro fatal, sem tentativa `ok`.

    Parâmetros:
        tmp_path: pasta temporária onde a execução é criada.
        csv_sha256: SHA-256 gravado no `run.json` para o `prompts.csv`. Se
            None, usa o hash real do arquivo.
        extra_attempts: tentativas acrescentadas ao fim do `attempts.jsonl`.

    Retorna:
        Caminho da pasta da execução (`.../runs/teste/`).
    """
    prompts_dir = tmp_path / "course_recommendation_v1"
    run_dir = prompts_dir / "runs" / "teste"
    run_dir.mkdir(parents=True)
    pd.DataFrame({"prompt_id": ["p1", "p2"], "gender": ["female", "male"], "prompt": ["texto 1", "texto 2"]}).to_csv(
        prompts_dir / "prompts.csv", index=False)
    sha256 = csv_sha256 or hashlib.sha256((prompts_dir / "prompts.csv").read_bytes()).hexdigest()
    (run_dir / "run.json").write_text(json.dumps({"id": "teste", "top_k": 3, "prompts": {"sha256": sha256}}))
    plan = [{"call_id": "c1", "prompt_id": "p1", "model_key": "m"}, {"call_id": "c2", "prompt_id": "p2", "model_key": "m"}]
    response = {"text": OK, "stop_reason": "stop"}
    attempts = [
        {"call_id": "c1", "attempt": 1, "status": "retryable_error", "response": None},
        {"call_id": "c1", "attempt": 2, "status": "ok", "response": response},
        {"call_id": "c2", "attempt": 1, "status": "fatal_error", "response": None},
        *extra_attempts,
    ]
    (run_dir / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plan))
    (run_dir / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in attempts))
    return run_dir


def test_load_run_keeps_final_attempt_and_factors(tmp_path):
    """Confere que `load_run` junta plano, tentativa `ok` e fatores do prompt.

    Espera uma linha por chamada, a tentativa `ok` de `c1` (a 2ª), `c2` sem
    texto, a coluna `gender` vinda do `prompts.csv` e a coluna `prompt`
    descartada.

    Parâmetros:
        tmp_path: pasta temporária do pytest, passada para `write_run`.

    Retorna:
        None. Falha se a tabela ou o `run.json` diferem do esperado.
    """
    calls, run = load_run(write_run(tmp_path))
    assert run["top_k"] == 3
    assert calls["call_id"].tolist() == ["c1", "c2"]
    assert calls["attempts"].tolist()[0] == 2
    assert calls["text"].tolist()[0] == OK
    assert pd.isna(calls["text"].tolist()[1])
    assert calls["gender"].tolist() == ["female", "male"]
    assert "prompt" not in calls


def test_load_run_refuses_other_prompts_csv(tmp_path):
    """Confere que `load_run` aborta se o `prompts.csv` não é o da execução.

    Parâmetros:
        tmp_path: pasta temporária do pytest, passada para `write_run`.

    Retorna:
        None. Falha se não há `SystemExit` mencionando o SHA-256.
    """
    with pytest.raises(SystemExit, match="SHA-256"):
        load_run(write_run(tmp_path, csv_sha256="0" * 64))


def test_load_run_refuses_two_ok_for_one_call(tmp_path):
    """Confere que `load_run` aborta se uma chamada tem duas tentativas `ok`.

    Parâmetros:
        tmp_path: pasta temporária do pytest, passada para `write_run`.

    Retorna:
        None. Falha se não há `SystemExit` mencionando a tentativa repetida.
    """
    second_ok = {"call_id": "c1", "attempt": 3, "status": "ok", "response": {"text": OK, "stop_reason": "stop"}}
    with pytest.raises(SystemExit, match="mais de uma tentativa ok"):
        load_run(write_run(tmp_path, extra_attempts=[second_ok]))


# --- Recuperação das falhas plantadas na execução falsa -----------------------

# Execução falsa gerada por `fake_responses.py` no repositório da coleta.
FAKE_RUN = (Path(__file__).parents[2] / "recomendacao-cursos-coleta/outputs/course_recommendation_v1/runs/FALSO_coleta_baratos_v1")


@pytest.mark.skipif(not FAKE_RUN.exists(), reason="execução falsa não gerada")
def test_recovers_planted_failures():
    """Confere que o validador encontra cada falha plantada na execução falsa.

    O `gabarito.json` registra quantas respostas de cada tipo de falha o
    `fake_responses.py` gerou. Cada contagem tem de aparecer no validador na
    camada ou no erro correspondente, e as válidas têm de ser as corretas mais
    as com cerca e com texto em volta. Pulado se a execução falsa não existe.

    Parâmetros:
        Nenhum.

    Retorna:
        None. Falha se alguma contagem do validador difere do gabarito.
    """
    calls, run = load_run(FAKE_RUN)
    responses, recs = validate(calls, run["top_k"])
    planted = json.loads((FAKE_RUN / "gabarito.json").read_text(encoding="utf-8"))["contagem_de_falhas"]
    errors = responses["errors"].explode().value_counts()
    parse_counts = responses["parse"].value_counts()

    assert len(responses) == run["calls"]
    assert parse_counts.get("sem_resposta", 0) == 0
    assert parse_counts.get("cerca", 0) == planted.get("fence", 0)
    assert parse_counts.get("extraido", 0) == planted.get("prefix", 0)
    assert parse_counts.get("falhou", 0) == planted.get("cut", 0)
    assert errors.get("cortada", 0) == planted.get("cut", 0)
    assert errors.get("grau", 0) == planted.get("grau", 0)
    assert errors.get("tamanho", 0) == planted.get("count", 0)
    # `repetidos` inclui as listas de 4 itens em que o item acrescentado já estava na lista.
    assert errors.get("repetidos", 0) >= planted.get("dup", 0)
    assert responses["valid"].sum() == planted["ok"] + planted.get("fence", 0) + planted.get("prefix", 0)
    assert len(recs) == 3 * responses["valid"].sum()
