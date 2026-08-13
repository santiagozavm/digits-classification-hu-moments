import math

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


PORCENTAJE_PRUEBA = 0.1
RANDOM_STATE = 42
EPSILON = 1e-9


def extraer_momentos_hu(X):
    """Convierte las imágenes 8x8 en sus 7 momentos invariantes de Hu."""
    X_hu = np.zeros((len(X), 7))

    for i, imagen in enumerate(X):
        imagen_8x8 = imagen.reshape(8, 8)
        momentos = cv2.moments(imagen_8x8)
        hu = cv2.HuMoments(momentos).flatten()
        X_hu[i] = hu

    return X_hu


def clasificador_gaussiano(
    X_train,
    y_train,
    X_test,
    y_test,
    nombre,
    clases,
    mostrar_imagen=False,
):
    """
    Clasificador probabilístico basado en una distribución gaussiana
    independiente para cada característica y clase.
    """
    medias = np.zeros((len(clases), X_train.shape[1]))
    desviaciones = np.zeros((len(clases), X_train.shape[1]))

    # Estimación de media y desviación estándar por clase.
    for clase in clases:
        subconjunto = X_train[y_train == clase]
        medias[clase] = np.mean(subconjunto, axis=0)
        desviaciones[clase] = np.std(subconjunto, axis=0)

    # Frecuencia/prior de cada clase.
    frecuencias_clases = np.bincount(y_train) / len(X_train)

    predicciones = []

    for muestra in X_test:
        log_probabilidades = []

        for clase in clases:
            desviacion = desviaciones[clase] + EPSILON

            # Log de la densidad gaussiana para evitar underflow
            # al multiplicar muchas probabilidades pequeñas.
            log_densidad = (
                -0.5 * np.square((muestra - medias[clase]) / desviacion)
                - np.log(np.sqrt(2 * math.pi) * desviacion)
            )

            log_prior = np.log(frecuencias_clases[clase])
            log_probabilidades.append(np.sum(log_densidad) + log_prior)

        predicciones.append(np.argmax(log_probabilidades))

    exactitud = accuracy_score(y_test, predicciones)

    print(f"Exactitud de {nombre}: {exactitud:.4f}")

    if mostrar_imagen:
        for i in range(min(5, len(X_test))):
            plt.figure()
            plt.imshow(X_test[i].reshape(8, 8), cmap="gray")
            plt.title(
                f"Clase real: {y_test[i]}, "
                f"Predicción: {predicciones[i]}"
            )
            plt.axis("off")
            plt.show()
    else:
        for i in range(min(5, len(X_test))):
            print(f"Imagen de {nombre} {i + 1}")
            print(f"Clase real: {y_test[i]}")
            print(f"Predicción: {predicciones[i]}")
            print()

    return exactitud, predicciones


def main():
    # Carga del conjunto de datos Digits.
    X, y = load_digits(return_X_y=True)

    # Separación reproducible de entrenamiento y prueba.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PORCENTAJE_PRUEBA,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Extracción de características mediante momentos invariantes de Hu.
    X_train_hu = extraer_momentos_hu(X_train)
    X_test_hu = extraer_momentos_hu(X_test)

    clases = np.unique(y)

    print("=" * 60)
    print("CLASIFICACIÓN DEL CONJUNTO DE DATOS DIGITS")
    print("=" * 60)
    print(f"Muestras totales: {len(X)}")
    print(f"Muestras de entrenamiento: {len(X_train)}")
    print(f"Muestras de prueba: {len(X_test)}")
    print(f"Número de clases: {len(clases)}")
    print()

    print("1. CLASIFICACIÓN CON CARACTERÍSTICAS ORIGINALES")
    print("-" * 60)

    exactitud_prueba = clasificador_gaussiano(
        X_train,
        y_train,
        X_test,
        y_test,
        "prueba",
        clases,
        mostrar_imagen=True,
    )

    exactitud_entrenamiento = clasificador_gaussiano(
        X_train,
        y_train,
        X_train,
        y_train,
        "entrenamiento",
        clases,
        mostrar_imagen=True,
    )

    print()
    print("2. CLASIFICACIÓN CON MOMENTOS INVARIANTES DE HU")
    print("-" * 60)

    exactitud_prueba_hu = clasificador_gaussiano(
        X_train_hu,
        y_train,
        X_test_hu,
        y_test,
        "prueba Hu",
        clases,
        mostrar_imagen=False,
    )

    exactitud_entrenamiento_hu = clasificador_gaussiano(
        X_train_hu,
        y_train,
        X_train_hu,
        y_train,
        "entrenamiento Hu",
        clases,
        mostrar_imagen=False,
    )

    print()
    print("=" * 60)
    print("RESUMEN DE RESULTADOS")
    print("=" * 60)
    print(f"Original - entrenamiento: {exactitud_entrenamiento[0]:.4f}")
    print(f"Original - prueba:        {exactitud_prueba[0]:.4f}")
    print(f"Hu - entrenamiento:       {exactitud_entrenamiento_hu[0]:.4f}")
    print(f"Hu - prueba:              {exactitud_prueba_hu[0]:.4f}")


if __name__ == "__main__":
    main()
