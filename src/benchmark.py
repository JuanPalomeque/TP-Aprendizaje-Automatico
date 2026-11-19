"""Benchmark de modelos con la misma CV para todos.

Origen: base de conocimiento del curso (kb/code/benchmark.py). Se copió sin cambios en la lógica;
solo se sacó la demo del final.

- X, y tienen que ser SOLO train: el test se usa una vez, al final.
- `cv` tiene que ser un splitter con semilla (StratifiedKFold con shuffle=True y random_state).
- Métricas `neg_*` de sklearn se devuelven en positivo y se rankean de menor a mayor.
- `delta_vs_mejor` / `delta_desvio`: diferencia fold a fold contra el mejor. Si |delta| <= delta_desvio,
  la diferencia está dentro del ruido de la CV (`empate_con_mejor` = True).
"""
from __future__ import annotations

import time
import warnings
from numbers import Integral

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


def _avisar_semillas(nombre, estimador):
    """Advierte si algún `random_state` del estimador quedó en None (resultado no reproducible)."""
    sueltos = [k for k, v in estimador.get_params(deep=True).items()
               if k.endswith("random_state") and v is None]
    if sueltos:
        warnings.warn(f"{nombre}: random_state sin fijar en {sueltos}", stacklevel=3)


def armar_pipeline(estimador, preprocesador=None):
    """Pipeline([('pre', preprocesador), ('model', estimador)]) con copias limpias de ambos."""
    if preprocesador is None:
        return Pipeline([("model", clone(estimador))])
    return Pipeline([("pre", clone(preprocesador)), ("model", clone(estimador))])


def evaluar_modelos(modelos, X, y, preprocesador=None, cv=None, scoring=None, *,
                    n_jobs=None, return_train_score=False):
    """Evalúa varios modelos con el mismo Pipeline y la misma CV.

    modelos : dict nombre -> estimador sin entrenar.
    X, y : datos de ENTRENAMIENTO.
    preprocesador : transformer o None; se clona por modelo.
    cv : splitter de sklearn con semilla (obligatorio).
    scoring : str | list[str]; la primera métrica define el ranking.
    return_train_score : agrega `<métrica>_train` y `<métrica>_gap` (diagnóstico sesgo-varianza).

    Devuelve un DataFrame por modelo, ordenado por ranking. Los scores por fold quedan en df.attrs["folds"].
    """
    if cv is None or isinstance(cv, Integral):
        raise TypeError("cv debe ser un splitter con semilla, p. ej. "
                        "StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)")
    if scoring is None:
        raise ValueError("scoring es obligatorio: elegí la métrica según el costo del error")
    metricas = [scoring] if isinstance(scoring, str) else list(scoring)
    principal = metricas[0]

    filas, folds = [], {}
    for nombre, estimador in modelos.items():
        pipe = armar_pipeline(estimador, preprocesador)
        _avisar_semillas(nombre, pipe)
        t0 = time.perf_counter()
        r = cross_validate(pipe, X, y, cv=cv, scoring=metricas, n_jobs=n_jobs,
                           return_train_score=return_train_score, error_score="raise")
        fila = {"modelo": nombre}
        for m in metricas:
            signo = -1.0 if m.startswith("neg_") else 1.0
            etiqueta = m.removeprefix("neg_")
            test = signo * r[f"test_{m}"]
            fila[f"{etiqueta}_media"] = test.mean()
            fila[f"{etiqueta}_desvio"] = test.std()
            if return_train_score:
                train = signo * r[f"train_{m}"]
                fila[f"{etiqueta}_train"] = train.mean()
                fila[f"{etiqueta}_gap"] = abs(train.mean() - test.mean())
            if m == principal:
                folds[nombre] = test
        fila["fit_s"] = r["fit_time"].mean()
        fila["score_s"] = r["score_time"].mean()
        fila["total_s"] = time.perf_counter() - t0
        filas.append(fila)

    df = pd.DataFrame(filas).set_index("modelo")
    etiqueta = principal.removeprefix("neg_")
    menor_es_mejor = principal.startswith("neg_")
    df["rank"] = df[f"{etiqueta}_media"].rank(ascending=menor_es_mejor, method="min").astype(int)
    df = df.sort_values("rank")

    mejor = df.index[0]
    deltas = {n: folds[n] - folds[mejor] for n in df.index}
    df["delta_vs_mejor"] = [deltas[n].mean() for n in df.index]
    df["delta_desvio"] = [deltas[n].std() for n in df.index]
    df["empate_con_mejor"] = [bool(abs(d.mean()) <= d.std()) for d in deltas.values()]
    df.loc[mejor, "empate_con_mejor"] = True
    df.attrs["folds"] = folds
    df.attrs["metrica_principal"] = etiqueta
    return df


def resumen(df, decimales=4):
    """Vista compacta para el informe: métricas, diferencia con el mejor, ranking y empate (sin tiempos)."""
    cols = [c for c in df.columns if c.endswith(("_media", "_desvio")) and not c.startswith("delta_")]
    cols += ["delta_vs_mejor", "rank", "empate_con_mejor"]
    return df[cols].round(decimales)
