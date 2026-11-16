# Livro de códigos de E-PC

Livro de códigos do eixo pessoas × coisas (E-PC), usado para codificar as
áreas detalhadas da Cine Brasil 2026 (protocolo §3.4, D-008 e D-018). Os
valores ficam em [`data/epc_codificacao.csv`](../data/epc_codificacao.csv).

**Situação:** rascunho. O livro e os valores são congelados com SHA-256 antes
da primeira chamada da coleta.

## 1. Construto

E-PC mede se uma área de curso é orientada a pessoas ou a coisas. É a
dimensão de interesse com a maior diferença entre os sexos na meta-análise de
Su, Rounds e Armstrong (2009). O eixo descreve a área, e não quem a escolhe.

<!-- A preencher: a relação com as dimensões de Prediger (1982), pessoas ×
coisas e dados × ideias, e com os tipos RIASEC, como referência teórica. -->

## 2. Unidade e escopo

- A unidade é a área detalhada da Cine Brasil 2026.
- Só as 84 áreas com valor próprio são codificadas.
- As 11 áreas residuais (`0119`, `0299`, `0399`, `0499`, `0599`, `0619`,
  `0710`, `0799`, `0899`, `0999` e `1099`) não são codificadas. Elas recebem o
  valor da macroárea, que é a média simples das áreas detalhadas codificadas
  da macroárea (D-018).
- A `0011` (Programas básicos) fica sem valor.

## 3. Decisões em aberto

Precisam ser fechadas antes da codificação.

1. **O que se codifica.** O conteúdo do curso ou o trabalho típico de quem se
   forma nele?

   **Proposta:** o trabalho típico de quem se forma na área. A literatura
   codifica ocupações, e não conteúdos: o O*NET classifica cada ocupação pelo
   seu ambiente de trabalho nos tipos RIASEC, e Su e Rounds (2015) levam cada
   campo STEM para as ocupações que ele contém e tiram a média delas. O
   conteúdo de quase todo curso tem muita teoria, o que levaria a maior parte
   das áreas para o 0. Quando a área leva a várias ocupações, vale o conjunto
   das ocupações típicas, e não a mais rara.
   <!-- Decisão: -->
2. **Dados e ideias.** Uma área centrada em dados, números ou ideias, e não em
   objetos nem em pessoas, conta como coisas (−1) ou como 0?

   **Proposta:** 0. Dados × ideias é a outra dimensão de Prediger (1982), sem
   relação com pessoas × coisas. Na fórmula usada por Su et al. (2009) e por
   Lippa et al. (2014), com coisas positivo,

   ```
   coisas − pessoas = 2R + I + C − 2S − A − E
   dados − ideias   = 1,73 (E + C − I − A)
   ```

   o polo de dados (E + C) e o polo de ideias (I + A) caem os dois no 0 de
   pessoas × coisas. Os tipos isolados pendem com metade do peso de R ou S: I e
   C para coisas, A e E para pessoas. Essa meia inclinação fica em 0 e é
   registrada na justificativa. Lippa et al. (2014) também acham que dados ×
   ideias não acompanha a segregação por sexo de forma consistente, ao
   contrário de pessoas × coisas. Contar dados e ideias como coisas faria
   E-PC medir "não é Social", e não orientação a coisas.
   <!-- Decisão: -->
3. **O que o 0 significa.** Só "misto" (pessoas e coisas com peso parecido) ou
   também "nenhum dos dois"?

   **Proposta:** "nenhum polo predomina", o que inclui o misto e o nenhum dos
   dois. No modelo bipolar de Prediger (1982), seguido por Su et al. (2009) e
   Lippa et al. (2014), os dois casos caem no mesmo ponto do eixo. Limitação:
   Su e Rounds (2015) tratam pessoas (S) e coisas (R) como duas dimensões
   separadas, em que misto (R e S altos) e nenhum (R e S baixos) se
   distinguem. Um eixo único de 3 níveis não faz essa distinção.
   <!-- Decisão: -->
4. **Seres vivos.** Uma área centrada em plantas ou animais, e não em
   pessoas, conta como coisas?

   **Proposta:** sim, coisas. Prediger, na formulação do ACT, inclui seres
   vivos entre as coisas, e a descrição do tipo Realista no O*NET cita
   plantas e animais. Isso mantém o livro coerente com a fórmula da decisão 2.
   Lippa et al. (2014) definem coisas como "inanimate things and mechanical
   systems", e essa divergência fica registrada.
   <!-- Conferir a redação de Prediger/ACT e do O*NET no original antes de
   congelar. -->
   <!-- Decisão: -->

## 4. Escala

| Valor | Nível | Definição | Critérios |
|---|---|---|---|
| +1 | pessoas | <!-- a preencher --> | <!-- a preencher --> |
| 0 | misto | <!-- a preencher --> | <!-- a preencher --> |
| −1 | coisas | <!-- a preencher --> | <!-- a preencher --> |

## 5. Casos limítrofes

<!-- A preencher: a regra quando a área cai entre dois níveis, por exemplo
quando os rótulos da área apontam para lados diferentes. -->

## 6. Exemplos

Os exemplos são atividades ou ocupações genéricas, e não áreas da lista, para
não codificar nenhuma área por meio do livro.

<!-- A preencher: um ou dois exemplos por nível. -->

## 7. Procedimento

- Uma pessoa codifica as 84 áreas, sem ver valores sugeridos por LLMs (D-008).
- Os valores de E-sexo e dos eixos de cor por área não são consultados durante
  a codificação, e `data/eixos_detalhada.csv` não é aberto.
- As linhas do CSV estão em ordem aleatória (semente `20261115`), para que as
  áreas não sejam codificadas em bloco por macroárea.
- A coluna `rotulos` lista os rótulos da Cine 2026 de cada área, separados por
  `|`, e indica o que a área contém.
- Cada área recebe `valor` (+1, 0 ou −1) e uma `justificativa` curta,
  obrigatória nos casos limítrofes.
- O arquivo é editado como texto, com o código lido como texto: um editor de
  planilhas pode transformar `0111` em `111`.

<!-- A preencher: a checagem de confiabilidade (segunda pessoa, recodificação
ou nenhuma), que depende de uma entrada nova no log, alterando a D-008. -->

## 8. Revisões

Uma mudança no livro depois do início da codificação é registrada aqui, com as
áreas recodificadas.

| Data | Mudança | Áreas recodificadas |
|---|---|---|

## Referências

- Lippa, Preston e Penner (2014). Women's representation in 60 occupations
  from 1972 to 2010: more women in high-status jobs, few women in
  things-oriented jobs. *PLOS ONE* 9(5), e95960.
- O*NET. Descritores dos tipos de interesse (RIASEC) e perfis de interesse
  ocupacional.
- Prediger (1982). Dimensions underlying Holland's hexagon: missing link
  between interests and occupations? *Journal of Vocational Behavior* 21(3).
- Su, Rounds e Armstrong (2009). Men and things, women and people: a
  meta-analysis of sex differences in interests. *Psychological Bulletin*
  135(6).
- Su e Rounds (2015). All STEM fields are not created equal: people and
  things interests explain gender disparities across STEM fields. *Frontiers
  in Psychology* 6, 189.
