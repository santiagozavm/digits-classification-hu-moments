# Resultados

Ejecutar:

```bash
python src/clasificador.py
```

Después de ejecutar el programa, colocar aquí los resultados reales.

| Representación | Características | Entrenamiento | Prueba |
|---|---:|---:|---:|
| Original | 64 | 67% | 67% |
| Momentos de Hu | 7 | 41% | 38% |

## Observaciones

- La representación con las características originales obtuvo una exactitud de **67.78 % en el conjunto de prueba**, mientras que la representación mediante momentos invariantes de Hu obtuvo **37.78 %**.
- La reducción de **64 a 7 características** disminuyó considerablemente la cantidad de información disponible para el clasificador y afectó negativamente el desempeño.
- En las características originales, la exactitud de entrenamiento (**67.41 %**) y prueba (**67.78 %**) fue muy similar, por lo que no se observa una diferencia importante entre ambos conjuntos.
- En los momentos de Hu se obtuvo una diferencia mayor entre entrenamiento (**41.00 %**) y prueba (**37.78 %**), aunque ambos resultados fueron inferiores a los obtenidos con las características originales.
- Los resultados muestran que una menor cantidad de características no necesariamente produce una mejor clasificación. En este caso, los momentos de Hu redujeron la dimensionalidad, pero también eliminaron información útil para distinguir algunos de los dígitos.
- Para este conjunto de datos y el clasificador utilizado, las características originales proporcionaron una representación más adecuada que los momentos invariantes de Hu.
