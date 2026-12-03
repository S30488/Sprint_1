# ADR-2: Wybór modelu produkcyjnego

- **Status:** przyjęty
- **Sprint:** S3
- **Autor:** Jakub Okurowski
- **Recenzent:** do uzupełnienia przez członka zespołu

## Kontekst

W Sprincie 3 porównaliśmy modele klasyczne i AutoGluon. Model produkcyjny musi mieć dobrą
jakość, ale powinien również działać wystarczająco szybko i mieścić się w pamięci API.

Wszystkie modele korzystały z tego samego splitu: 2280 rekordów treningowych i 570 testowych.

## Rozważone modele

- LogisticRegression
- RandomForest
- GradientBoosting
- AutoGluon `medium_quality`
- AutoGluon `best_quality`

## Decyzja

Wybraliśmy AutoGluon `medium_quality`, zapisany jako `autogluon_medium`.

| Metryka | Wartość |
|---|---:|
| F1 | 0.864 |
| Recall | 0.854 |
| Precision | 0.874 |
| Accuracy | 0.958 |
| Rozmiar pakietu | około 35 MB |
| Pamięć po wczytaniu | około 110 MB |

Model `best_quality` osiągnął wyższe F1 równe 0.877, ale był około trzy razy większy
i znacznie wolniejszy. Różnica jakości nie uzasadniała większego kosztu działania.
