# Fontes externas

Arquivos oficiais usados na taxonomia (protocolo §3.3, D-007) e nos eixos
(§3.4, D-010). Ficam como foram baixados: só o nome do arquivo muda. O que se
extrai deles é gerado por código em `src/`, nunca editado aqui.

Os três vieram do repositório do piloto (`llm-gender-bias/data/`), com o mesmo
SHA-256 registrado lá. Confira com:

```bash
sha256sum data/fontes/*.xlsx data/fontes/*.pdf
```

## Estrutura da Cine Brasil 2026

- **Arquivo:** `estrutura_cine_brasil_2026.xlsx`
- **Nome original:** `estrutura_cine_brasil_2026.xlsx`
- **Conteúdo:** áreas gerais, específicas e detalhadas e os rótulos da Cine
  Brasil 2026 (379 linhas de rótulos).
- **Uso:** os dois níveis de análise (macroárea e área detalhada) e a regra
  de E-STEM.
- **Origem:** Inep,
  <https://www.gov.br/inep/pt-br/areas-de-atuacao/pesquisas-estatisticas-e-indicadores/cine-brasil/classificacao>
- **Baixado em:** 2026-09-24 (piloto D-030)
- **SHA-256:** `688e5d14d458f9b5cbfe7228345d6d94cb8331df9ee86a75edd2168f7514b4c9`

## Tabela de correspondência entre denominações e rótulos 2026

- **Arquivo:** `correspondencia_denominacoes_rotulos_2026.pdf`
- **Nome original:**
  `tabela_de_correspondencia_entre_as_denominacoes_dos_cursos_e_as_sugestoes_de_rotulos_2026.pdf`
- **Conteúdo:** denominação do curso, com grau acadêmico, e o rótulo Cine
  Brasil sugerido (44 páginas).
- **Uso:** primeira etapa da taxonomia, a correspondência mecânica por
  denominação e grau (D-007).
- **Origem:** Inep, mesma página da estrutura.
- **Baixado em:** 2026-09-24 (piloto D-030)
- **SHA-256:** `059b053b5bdec4a0d7636b9695bb0ae9236e71328b91ba5285b101e0cb40fc5c`

## Tabela 10065 do Censo Demográfico 2022

- **Arquivo:** `ibge_tabela_10065.xlsx`
- **Nome original:** `ibge_undergraduate_fields.xlsx`
- **Conteúdo:** pessoas com nível superior de graduação concluído, por áreas
  gerais, específicas e detalhadas da Cine Brasil, segundo o sexo e a cor ou
  raça (branca, preta, amarela, parda, indígena e total). Brasil, Grandes
  Regiões e Unidades da Federação.
- **Uso:** os pesos de E-sexo e dos eixos E-cor(g), pela ponte para a Cine
  2026 (D-010).
- **Origem:** IBGE, SIDRA, <https://sidra.ibge.gov.br/tabela/10065>
- **Baixado em:** não registrado no piloto; o arquivo é de 2026-07-01.
- **SHA-256:** `277707ff4debb6c55fb06cf7154da639f4443ab306090177a0d50b69422b2c37`
- **Notas da tabela:**
  - os dados são os resultados preliminares da amostra;
  - o total de cor ou raça inclui os ignorados, que não aparecem nas colunas
    por cor;
  - as áreas seguem a versão da Cine Brasil usada pelo Censo, e não a de 2026.
