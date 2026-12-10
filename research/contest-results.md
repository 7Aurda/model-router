> Устарел (09.12.2026, до лестницы Claude и сверки судьи). Актуальный отчёт — [contest-results.html](contest-results.html).

# Соревнование моделей: итоги

Замер, Inspect AI + inspect_evals; 50 задач на набор (`--sample-shuffle 42`), одинаковые у всех локальных моделей. ±  — стандартная ошибка; разница меньше двух ошибок может быть случайной.

## Локальные модели

| Набор | gemma4:26b | gemma4:26b-a4b-it-qat | qwen4-moe |
|---|---|---|---|
| humaneval | 96% ±3 (48/50) | 98% ±2 (49/50) | 90% ±4 (45/50) |
| bigcodebench | 60% ±7 (30/50) | 62% ±7 (31/50) | 52% ±7 (26/50) |
| bfcl | 82% ±5 (41/50) | 80% ±6 (40/50) | 80% ±6 (40/50) |
| ifeval | 94% ±3 (47/50) | 94% ±3 (47/50) | 80% ±6 (40/50) |
| mmlu_pro | 88% ±5 (44/50) | 80% ±6 (40/50) | 84% ±5 (42/50) |
| gpqa_diamond | 60% ±7 (30/50) | 44% ±7 (22/50) | 74% ±6 (37/50) |
| mgsm | 96% ±3 (48/50) | 96% ±3 (48/50) | 94% ±3 (47/50) |
| drop | 88% ±5 (44/50) | 90% ±4 (45/50) | 88% ±5 (44/50) |

Лучшая по 7 наборам без BFCL: **gemma4:26b**.

qwen4 в соревновании: `LLAMA_ARG_N_CPU_MOE=10` из 41 слоёв.

## qwen4 + 4-битный судья вместе

| Слоёв экспертов qwen4 в ОЗУ | Слоёв судьи на GPU | qwen4, ток/с | Судья, с | Видеопамять, МиБ | В памяти |
|---|---|---|---|---|---|
| 10 | 0 | 72.6 | [31.06, 10.72, 10.64, 10.49] | 19014 | clef-q4-g0:latest, qwen4-moe:latest |
| 10 | 8 | 72.1 | [3.87, 0.41, 0.4, 0.39] | 23004 | clef-q4-g8:latest, qwen4-moe:latest |
| 10 | 16 | 75.5 | [3.78, 0.33, 0.3, 0.33] | 24037 | clef-q4-g16:latest, qwen4-moe:latest |
| 14 | 0 | 58.2 | [14.24, 10.62, 10.62, 10.54] | 17160 | clef-q4-g0:latest, qwen4-moe:latest |
| 14 | 8 | 63.6 | [3.86, 0.45, 0.41, 0.42] | 21160 | clef-q4-g8:latest, qwen4-moe:latest |
| 14 | 16 | 58.4 | [3.76, 0.3, 0.34, 0.31] | 22191 | clef-q4-g16:latest, qwen4-moe:latest |
| 18 | 0 | 52.9 | [13.91, 10.7, 10.61, 10.55] | 15380 | clef-q4-g0:latest, qwen4-moe:latest |
| 18 | 8 | 29.4 | [3.82, 0.36, 0.38, 0.41] | 19380 | clef-q4-g8:latest, qwen4-moe:latest |
| 18 | 16 | 52.7 | [3.79, 0.29, 0.35, 0.33] | 20411 | clef-q4-g16:latest, qwen4-moe:latest |

## Лестница Claude (вариант C)

Где решена задача, которую лучшая локальная не решила 3 из 3 (самая дешёвая ступень):

| Набор | haiku·medium | haiku·high | sonnet·medium | sonnet·high | opus·medium | opus·high | opus·max | не решено никем |
|---|---|---|---|---|---|---|---|---|
| humaneval | 20 | 0 | 2 | 0 | 0 | 0 | 0 | |
| bigcodebench | 31 | 1 | 7 | 4 | 3 | 0 | 1 | |
| ifeval | 20 | 0 | 1 | 1 | 0 | 1 | 0 | |
| mmlu_pro | 22 | 2 | 0 | 0 | 1 | 0 | 0 | |
| gpqa_diamond | 39 | 2 | 1 | 2 | 1 | 0 | 0 | |
| mgsm | 22 | 1 | 1 | 0 | 0 | 0 | 0 | |
| drop | 21 | 0 | 3 | 0 | 0 | 0 | 1 | |

Контроль (задачи, решённые лучшей локальной 3 из 3) и effort low:

- haiku-high: drop 0% ±0 (0/5); mgsm 50% ±35 (1/2); gpqa_diamond 29% ±17 (2/7); mmlu_pro 40% ±22 (2/5); ifeval 0% ±0 (0/2); bigcodebench 6% ±6 (1/17)
- haiku-low: drop 100% ±0 (10/10); mgsm 100% ±0 (10/10); gpqa_diamond 100% ±0 (10/10); mmlu_pro 100% ±0 (10/10); ifeval 100% ±0 (10/10); bigcodebench 100% ±0 (10/10); humaneval 100% ±0 (10/10)
- haiku-medium: drop 78% ±8 (21/27); mgsm 92% ±6 (22/24); gpqa_diamond 85% ±5 (39/46); mmlu_pro 81% ±7 (22/27); ifeval 87% ±7 (20/23); bigcodebench 63% ±7 (31/49); humaneval 91% ±6 (20/22)
- opus-high: drop 0% ±0 (0/3); gpqa_diamond 0% ±0 (0/1); mmlu_pro 0% ±0 (0/2); ifeval 100% ±0 (1/1); bigcodebench 0% ±0 (0/3)
- opus-max: drop 33% ±27 (1/3); gpqa_diamond 0% ±0 (0/1); mmlu_pro 0% ±0 (0/2); bigcodebench 33% ±27 (1/3)
- opus-medium: drop 77% ±12 (10/13); mgsm 100% ±0 (10/10); gpqa_diamond 92% ±8 (11/12); mmlu_pro 85% ±10 (11/13); ifeval 91% ±9 (10/11); bigcodebench 75% ±11 (12/16); humaneval 100% ±0 (10/10)
- sonnet-high: drop 0% ±0 (0/3); gpqa_diamond 50% ±25 (2/4); mmlu_pro 0% ±0 (0/3); ifeval 50% ±35 (1/2); bigcodebench 40% ±15 (4/10)
- sonnet-low: drop 100% ±0 (10/10); mgsm 100% ±0 (10/10); gpqa_diamond 100% ±0 (10/10); mmlu_pro 100% ±0 (10/10); ifeval 100% ±0 (10/10); bigcodebench 100% ±0 (10/10); humaneval 100% ±0 (10/10)
- sonnet-medium: drop 88% ±6 (22/25); mgsm 100% ±0 (21/21); gpqa_diamond 84% ±7 (21/25); mmlu_pro 87% ±7 (20/23); ifeval 86% ±7 (19/22); bigcodebench 69% ±8 (25/36); humaneval 100% ±0 (20/20)

Вызовов Claude: {'haiku': 326, 'sonnet': 264, 'opus': 104}
