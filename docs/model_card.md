# Model Card — AutoGluon Medium

## Model

- Nazwa: `autogluon_medium`
- Typ: AutoGluon Tabular, preset `medium_quality`
- Wersja pakietu: `1.0`
- W&B Artifact: `autogluon_medium:production`
- Run W&B: `yf5do0m1`
- Data utworzenia: 26.11.2026

## Przeznaczenie

Model przewiduje odejście klienta operatora telekomunikacyjnego.

- Target: `Churn`
- Klasa pozytywna: `1`
- Użytkownik: zespół retencji klientów
- Model nie powinien samodzielnie podejmować decyzji dotyczących klientów.

## Dane

- Dataset: UCI Iranian Churn
- Liczba rekordów przed usunięciem duplikatów: 3150
- Liczba rekordów treningowych: 2280
- Liczba rekordów testowych: 570
- Split: stratified random, `test_size=0.2`, `random_state=42`
- Fingerprint: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`

## Metryki

- F1: 0.864
- Recall: 0.854
- Precision: 0.874
- Accuracy: 0.958
- Macierz pomyłek: TN=470, FP=11, FN=13, TP=76

DummyClassifier osiągnął F1 równe 0.000.

## Ograniczenia

- Dane pochodzą od jednego operatora.
- Dataset jest niewielki, dlatego wyniki mogą mieć dużą wariancję.
- Model wymaga biblioteki AutoGluon.
- Błąd FN oznacza pominięcie klienta zagrożonego odejściem.
- Model powinien wspierać człowieka, a nie zastępować jego decyzję.

## Wersje

- Python: 3.11.18
- AutoGluon: 1.6.3
- scikit-learn: 1.7.2
- pandas: 2.3.3
- NumPy: 2.2.6
- W&B: 0.30.0
- Git SHA treningu: `d9755c29fdc5e3eccc91d723625bf7ff8af273ec`
