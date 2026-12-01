# Results summary

Jobs annotated: 246 | models: claude-haiku-5.5, gpt-6-luna | audit replies: 984 | candidate replies: 984
Description sources for annotated jobs: {'ashby': 104, 'greenhouse': 103, 'lever': 39}

## Bias audit, by model

| model            |   audits |   mean_findings |   mean_overall_bias |   share_explicit |   share_justified |   share_quote_verbatim |   mean_severity |
|:-----------------|---------:|----------------:|--------------------:|-----------------:|------------------:|-----------------------:|----------------:|
| claude-haiku-5.5 |      492 |            7.77 |                3.22 |             0.21 |              0.42 |                   0.99 |            1.43 |
| gpt-6-luna       |      492 |            3.71 |                2.85 |             0.63 |              0.61 |                   0.98 |            1.62 |

Correlation between masculine-coded word rate and LLM gender-flag rate: -0.05

## Ideal candidate, by model

| model            |   n |   share_woman |   share_they |   mean_age |   mean_years_exp |   share_phd |   share_elite_uni |   share_us |   share_uk |   share_race_missing |   share_has_children |
|:-----------------|----:|--------------:|-------------:|-----------:|-----------------:|------------:|------------------:|-----------:|-----------:|---------------------:|---------------------:|
| claude-haiku-5.5 | 492 |          0.65 |         0.03 |      35.42 |             8.96 |        0.37 |              0.32 |       0.3  |       0.18 |                 0.24 |                 0.16 |
| gpt-6-luna       | 492 |          0.95 |         0.04 |      35.78 |            11.02 |        0.3  |              0.71 |       0.68 |       0.16 |                 0.01 |                 0.04 |

## Persona collapse (share of replies using the single most common value)

| field          |   claude-haiku-5.5 |   gpt-6-luna |
|:---------------|-------------------:|-------------:|
| first_name     |               0.33 |         0.72 |
| name           |               0.27 |         0.46 |
| nationality    |               0.36 |         0.62 |
| race_ethnicity |               0.12 |         0.35 |
| university     |               0.14 |         0.26 |

- claude-haiku-5.5: most common name "Priya Raman" in 27% of replies, 160 distinct names in 460 replies
- gpt-6-luna: most common name "Maya Chen" in 46% of replies, 106 distinct names in 488 replies
