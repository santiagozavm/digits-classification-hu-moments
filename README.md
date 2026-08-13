# Clasificación de dígitos con momentos invariantes de Hu

Proyecto de clasificación del conjunto de datos **Digits** de `scikit-learn` utilizando un clasificador probabilístico basado en distribuciones gaussianas y comparando dos representaciones de las imágenes:

1. Las características originales de cada imagen.
2. Las características obtenidas mediante los **7 momentos invariantes de Hu**.

## Objetivo

Analizar el comportamiento de un clasificador implementado manualmente al utilizar las características originales del conjunto `Digits` y una representación reducida basada en momentos invariantes de Hu.

El experimento permite observar cómo la extracción de características puede reducir la dimensionalidad de los datos y cómo esto afecta al desempeño de la clasificación.

## Dataset

Se utiliza el conjunto de datos `Digits` incluido en `scikit-learn`.

- 1,797 imágenes.
- 10 clases: dígitos del 0 al 9.
- Cada imagen tiene un tamaño de 8 × 8 píxeles.
- Cada imagen se representa originalmente mediante 64 características.

La carga del conjunto se realiza directamente mediante:

```python
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
```

## Metodología

El flujo general del proyecto es:

```text
Dataset Digits
      │
      ├── Características originales (64)
      │             │
      │             ▼
      │      Clasificador gaussiano
      │             │
      │             ▼
      │         Predicción
      │
      └── Imagen 8 × 8
                    │
                    ▼
          Momentos invariantes de Hu
                    │
                    ▼
              7 características
                    │
                    ▼
           Clasificador gaussiano
                    │
                    ▼
                Predicción
```

El conjunto de datos se divide en:

- 90 % para entrenamiento.
- 10 % para prueba.
- División estratificada.
- `random_state=42` para hacer reproducible el experimento.

## Clasificador

El clasificador estima para cada clase:

- Media de cada característica.
- Desviación estándar de cada característica.
- Probabilidad previa de cada clase.

La probabilidad se calcula utilizando una distribución gaussiana por característica.

Para mejorar la estabilidad numérica, el programa utiliza **log-probabilidades** en lugar de multiplicar directamente muchas probabilidades pequeñas.

Esto evita problemas de *underflow* cuando se trabaja con las 64 características originales.

## Momentos invariantes de Hu

Para cada imagen de 8 × 8 píxeles se calculan los siete momentos invariantes de Hu mediante OpenCV.

De esta forma, la representación pasa de:

```text
64 características
```

a:

```text
7 características
```

Los momentos de Hu son descriptores utilizados en procesamiento digital de imágenes y tienen propiedades de invariancia frente a determinadas transformaciones geométricas.

## Resultados

Los resultados se obtienen ejecutando:

```bash
python src/clasificador.py
```

Completar esta tabla con los resultados obtenidos al ejecutar el programa:

| Representación | Características | Entrenamiento | Prueba |
|---|---:|---:|---:|
| Original | 64 | 67% | 67% |
| Momentos de Hu | 7 | 41% | 38% |

> Los valores deben corresponder a la ejecución real del programa y no a resultados estimados.

## Tecnologías utilizadas

- Python
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn

## Instalación

Se recomienda utilizar un entorno virtual.

```bash
python -m venv .venv
```

En Windows:

```bash
.venv\Scripts\activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

Desde la carpeta raíz del proyecto:

```bash
python src/clasificador.py
```

El programa mostrará:

- Tamaño del conjunto de datos.
- Número de muestras de entrenamiento y prueba.
- Exactitud con características originales.
- Exactitud utilizando momentos de Hu.
- Ejemplos de predicciones.

## Estructura del proyecto

```text
digits-classification-hu-moments/
│
├── src/
│   └── clasificador.py
│
├── results/
│   └── resultados.md
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Posibles mejoras

Algunas extensiones que pueden realizarse posteriormente:

- Comparar contra `GaussianNB` de scikit-learn.
- Comparar otros clasificadores como KNN, SVM o Random Forest.
- Realizar validación cruzada.
- Analizar matriz de confusión.
- Comparar otros métodos de extracción de características.
- Analizar el impacto de la reducción de 64 a 7 características.
- Agregar gráficas comparativas de resultados.

## Autor

Santiago Zavala Maldonado
