# Model Card — AutoGluon Medium

## Model

- Nazwa: `autogluon_medium`
- Typ: AutoGluon Tabular, preset `medium_quality`
- Wersja pakietu: `1.0`
- W&B Artifact: `autogluon_medium:production`
- Run W&B: `yf5do0m1`


## Przeznaczenie

Model przewiduje odejście klienta operatora telekomunikacyjnego.

- Target: `Churn`
- Klasa pozytywna: `1`

## Dane

- Dataset: UCI Iranian Churn
- Liczba rekordów przed usunięciem duplikatów: 3150
- Liczba rekordów treningowych: 2280
- Liczba rekordów testowych: 570

## Metryki

- F1: 0.864
- Recall: 0.854
- Precision: 0.874
- Accuracy: 0.958
- Macierz pomyłek: TN=470, FP=11, FN=13, TP=76

DummyClassifier osiągnął F1 równe 0.000.

## Ograniczenia

- Dataset jest niewielki, dlatego wyniki mogą mieć dużą wariancję.
- Model wymaga biblioteki AutoGluon.
- Błąd FN oznacza pominięcie klienta zagrożonego odejściem.

## Wersje

- Python: 3.11.18
- AutoGluon: 1.6.3
- scikit-learn: 1.7.2
- pandas: 2.3.3
- NumPy: 2.2.6
- W&B: 0.30.0
