Trabajo practico de Aprendizaje de Máquina - CEIA UBA


Dataset: Dataset de clasificación estelar, Kaggle


Integrantes:


Jorge Mariano Gonzalez

Juan Alberto Palomeque

Francisco Carlos Ordoñez

Sofía Alejandra Diaz

Mariano Marchetta



## Datos

[Stellar Classification Dataset - SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) (fedesoriano, Kaggle). 100.000 objetos del Sloan Digital Sky Survey DR17, clasificados en galaxia, estrella o quásar.

El notebook baja los datos con `kagglehub`. Si no hay acceso a Kaggle, lee `data/star_classification.csv` (bajarlo a mano desde el link y descomprimirlo en `data/`; la carpeta no se sube al repo).

## Cómo correrlo

```
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook tp_ApMaq.ipynb
```

El notebook importa funciones de `src/`, así que hay que correrlo desde la carpeta del repo. En Colab: clonar el repo (`!git clone ...`), `%cd` a la carpeta, `!pip install -r requirements.txt` y subir el CSV a `data/`.

Probado con Python 3.13.
