# Clasificación de termografías mamarias mediante segmentación inspirada en Level Set y características profundas de redes neuronales convolucionales

Datos, resultados y scripts que respaldan el artículo homónimo enviado a la *Revista Capital Intelectual* (RCI).

**Autores:** Guillermo Pérez Ibarra, Santiago Tello-Mijares y Francisco Flores García
Departamento de Posgrado, Instituto Tecnológico de la Laguna, Tecnológico Nacional de México, Torreón, Coahuila, México.

## Método

![Diagrama del método](docs/diagrama_metodo.png)

1. **Segmentación preliminar y superpíxeles.** Otsu y SLIC con 500 superpíxeles y compacidad 10.
2. **Selección de regiones térmicas.** Conversión a HSI y división del tono normalizado H en 10 niveles. Se conservan los niveles 2, 9 y 10, que corresponden a los tonos rojos y amarillos de la paleta (temperaturas altas). La elección es *a priori*: no se ajustó con los resultados de los clasificadores.
3. **Máscaras elípticas.** K-means (K = 10) sobre la posición y los ejes de las elipses de ambas mamas. Es una etapa no supervisada: no usa la clase de la imagen.
4. **Fusión.** Las regiones se fusionan en una imagen de 100 × 100 × 3 que se redimensiona a 227 × 227 × 3.
5. **Características profundas.** Capa FC7 (4096 valores) de AlexNet **preentrenada en ImageNet, sin reentrenamiento ni ajuste fino**.
6. **Clasificación.** WEKA 3.9.7 con Bayes Net, J48, Random Forest, Voted Perceptron y perceptrón multicapa (MLP), con **validación cruzada agrupada por paciente** de 2, 5 y 10 particiones.

## Conjunto de datos

Las imágenes derivan de la base pública **DMR-IR** (*Database for Mastology Research with Infrared Image*):

> Silva, L. F., Saade, D. C. M., Sequeiros, G. O., Silva, A. C., Paiva, A. C., Bravo, R. S., & Conci, A. (2014). A new database for breast research with infrared image. *Journal of Medical Imaging and Health Informatics, 4*(1), 92–100. https://doi.org/10.1166/jmihi.2014.1226

- 1027 termogramas en vista frontal: 645 anormales y 382 normales.
- Unas 50 pacientes: 31 con diagnóstico anormal y 19 normal.
- De cada paciente, 20 imágenes del protocolo dinámico y 1 del estático.

Las imágenes originales de DMR-IR **no se redistribuyen** en este repositorio; solo se incluyen las imágenes fusionadas que produce el método.

`grupos_pacientes_estimados.csv` asigna cada imagen a una paciente. **Es una estimación** obtenida por similitud entre imágenes consecutivas, porque cada paciente forma un bloque de unas 21 imágenes casi idénticas. No corresponde a los identificadores oficiales de DMR-IR.

## Contenido

```
├── docs/                                  Diagrama del método (PNG y SVG)
├── imagenes_fusionadas/                   Imágenes que alimentan la CNN (100 × 100 × 3)
│   ├── 1/                                 645 anormales
│   └── 2/                                 382 normales
├── caracteristicas/
│   ├── AlexNet_fc7_ImageNet.zip           ARFF: 4096 características FC7 + clase, una fila por imagen
│   └── AlexNet_fc7_ImageNet_archivos.csv  Archivo de imagen que corresponde a cada fila del ARFF
├── grupos_pacientes_estimados.csv         Paciente estimada de cada imagen
├── resultados_weka/
│   ├── validacion_por_paciente/           Resultado principal: predicciones de WEKA por partición + resumen CSV
│   └── validacion_por_imagen/             Comparación: validación cruzada por imagen (WEKA -x)
└── scripts/
    ├── Extraer_caracteristicas_AlexNet.m  Extracción de características (MATLAB)
    └── particiones_por_paciente.py        Genera las particiones agrupadas por paciente
```

## Resultados

### Validación cruzada agrupada por paciente (resultado principal)

Todas las imágenes de una paciente quedan en la misma partición. Las pacientes se reparten entre particiones de forma estratificada por clase, con semilla 1. Métricas de la clase anormal (positiva), calculadas sobre las predicciones acumuladas de todas las particiones, con 10 particiones:

| Clasificador | ACC (%) | TPR (%) | SPC (%) | AUC |
|---|---|---|---|---|
| MLP | **84.81** | 88.53 | 78.53 | 0.884 |
| Random Forest | 81.89 | 87.44 | 72.51 | **0.915** |
| Voted Perceptron | 80.43 | 84.81 | 73.04 | 0.791 |
| Bayes Net | 80.23 | 80.93 | 79.06 | 0.800 |
| J48 | 76.05 | 84.34 | 62.04 | 0.707 |

**Por paciente.** Cada paciente recibe el diagnóstico que obtiene la mayoría de sus imágenes. Con 10 particiones, el MLP acierta en 43 de 50 pacientes (86 %), con una sensibilidad de 90.3 % y una especificidad de 78.9 %.

### Comparación: validación cruzada por imagen

Con la validación por imagen (`-x` de WEKA), el MLP alcanza 98.05 % de exactitud y Random Forest 97.76 %. Estas cifras están **sobrestimadas**: imágenes casi idénticas de una misma paciente quedan a la vez en entrenamiento y en prueba. Se incluyen solo para mostrar el efecto de esa fuga de información.

## Cómo reproducir

1. Descomprima `caracteristicas/AlexNet_fc7_ImageNet.zip` dentro de `caracteristicas/`.
2. Desde la raíz del repositorio, ejecute `python scripts/particiones_por_paciente.py`. Genera los pares `k{2,5,10}/tr{f}.arff` y `te{f}.arff`.
3. Evalúe cada par en WEKA, por ejemplo:
   ```
   java -cp weka.jar weka.classifiers.functions.MultilayerPerceptron -L 0.3 -M 0.2 -N 500 -H 10 \
        -t k10/tr0.arff -T k10/te0.arff -c last
   ```
4. Acumule las matrices de confusión de todas las particiones.

Configuración de los clasificadores:
- **BayesNet:** K2 con un padre como máximo, SimpleEstimator con α = 0.5, opción `-D`.
- **J48:** C = 0.25, M = 2.
- **RandomForest:** 100 árboles.
- **VotedPerceptron:** E = 1, I = 1.
- **MultilayerPerceptron:** `-L 0.3 -M 0.2 -N 500 -H 10`.

Para los demás parámetros se usaron los valores por defecto de WEKA.
