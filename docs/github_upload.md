# Публикация на GitHub

## Название репозитория

`regional-wage-causal-analysis`

## Краткое описание

Эконометрический анализ зарплат в двух регионах: детерминанты, Difference-in-Differences и ограничения причинной интерпретации.

## Topics

`econometrics`, `difference-in-differences`, `causal-inference`,
`wage-analysis`, `statsmodels`, `python`, `rlms-hse`

## Перед публикацией

- не добавлять исходные `.sav`, `.dta` и обработанный файл РМЭЗ;
- проверить, что в коммите нет личных данных респондентов;
- выполнить `pytest`;
- выполнить `python scripts/build_reported_figures.py`;
- после добавления локальных данных выполнить `python scripts/run_analysis.py`.

## Команды

```bash
git init
git add .
git commit -m "Add regional wage analysis"
git branch -M main
git remote add origin https://github.com/USERNAME/regional-wage-causal-analysis.git
git push -u origin main
```

