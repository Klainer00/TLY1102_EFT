# Evaluación Final Transversal (EFT) · TLY1102: Clasificación ASL (MLP vs CNN Optimizadas y Auditadas)

**Institución:** Duoc UC — Escuela de Informática y Telecomunicaciones  
**Asignatura:** Técnicas Avanzadas de Machine Learning I (`TLY1102`)  
**Integrantes:** Jeremy Concha · Bryan Jara · Eduardo Paredes  
**Docente:** Jazna Meza  
**Notebook Principal:** [`notebooks/TLY1102_EFT.ipynb`](notebooks/TLY1102_EFT.ipynb)  
**Variante del Equipo:** 10 letras estáticas del alfabeto dactilológico ASL (`A, B, C, D, E, I, L, M, N, O`) · Semillas `(50, 7, 54)` · Partición agrupada `grupos_por_clase_u2.25` (semilla `42`)

---

## 1. Descripción del Problema de Negocio

La comunicación accesible para personas sordas o con discapacidad auditiva requiere herramientas automáticas capaces de reconocer señas dactilológicas de forma rápida y confiable. En un caso de uso académico de traducción asistida de letras estáticas del alfabeto ASL (*American Sign Language*), el sistema debe recibir una imagen aislada de una mano en escala de grises (`28 × 28` píxeles), preprocesarla y entregar la letra predicha junto con su puntuación de confianza.

El desafío técnico central consiste en superar las limitaciones de modelos densos (MLP), que pierden la estructura espacial 2D de la imagen y son sensibles a desplazamientos o rotaciones leves, mediante una Red Neuronal Convolucional (CNN) regularizada, optimizada y auditada bajo un protocolo anti-fuga de datos.

---

## 2. Objetivos del Proyecto y KPIs

### 2.1 Objetivos
1. Implementar y comparar una **MLP** y una **CNN** bajo condiciones experimentales reproducibles y sin fuga de información entre particiones.
2. Medir de forma controlada el impacto individual y combinado de técnicas de regularización (**Early Stopping, Dropout, L2, Batch Normalization y Data Augmentation**).
3. Optimizar hiperparámetros mediante **Grid Search 1-D (barrido coordinado)** sobre validación agrupada.
4. Auditar el modelo final mediante métricas de clasificación, explicabilidad (**Grad-CAM** y **LIME**), pruebas de **robustez** ante perturbaciones y análisis de **sesgos/errores**.
5. Justificar con evidencia cuantitativa y cualitativa qué arquitectura constituye la mejor solución para el prototipo.

### 2.2 Definición de KPIs

| Tipo | KPI | Meta / Umbral | Resultado CNN Final | Resultado MLP Final | Cumplimiento |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Técnico (Desempeño)** | F1-Score Macro en Test | ≥ 0.90 | **0.9901 ± 0.0042** | 0.8549 ± 0.0093 | CNN Cumple |
| **Técnico (Equidad)** | Recall mínimo por clase (Test, sem. 50) | ≥ 0.85 | **0.942** (letra N) | 0.632 (letra N) | CNN Cumple |
| **Técnico (Generalización)** | Brecha Accuracy Train − Val | ≤ 0.05 (5 pp) | **0.0380** (val) | 0.2921 (val) | CNN Cumple |
| **Operacional (Negocio)** | Latencia de inferencia | < 1.0 ms/imagen | **0.0318 ms** | **0.0304 ms** | Ambos Cumplen |
| **Negocio (Robustez)** | F1 Macro ante rotación ±15° (Test, sem. 50) | ≥ 0.85 | **0.9456 / 0.9424** | 0.6515 / 0.6064 | CNN Cumple |

> **Cómo leer la tabla.** El F1 macro de test es la media ± DE de las tres semillas `(50, 7, 54)`. El recall mínimo por clase y la robustez provienen de la **corrida de referencia con semilla 50**: `0.942` es el recall de la letra `N` para la CNN en esa corrida (y `0.632` el de la MLP). La brecha Train − Val se mide sobre la validación agrupada (media de las tres corridas en el mismo pliegue). Todas las cifras de test se obtienen sobre un test oficial ya conocido por el equipo (ver §4).

---

## 3. Metodología (lectura del proyecto según CRISP-DM)

El notebook se organiza en las etapas **E0 → A → B → C → D** (referencias, regularización, búsqueda, evaluación final y auditoría). La siguiente correspondencia con las seis fases de **CRISP-DM** es una **interpretación del equipo** para presentar el proyecto; el cuaderno no declara este mapeo fase por fase, y la última fase corresponde a una demostración de inferencia, no a un despliegue.

1. **Comprensión del Negocio:** Caso de uso académico de reconocimiento dactilológico ASL, elección de la variante de 10 clases y definición de KPIs (estos KPIs se documentan en este README).
2. **Comprensión de los Datos (EDA):** Análisis de balance de clases sobre el train oficial (`11,238` imágenes) y diagnóstico de cercanía visual con 1-NN *leave-one-out* **dentro del train oficial** (`99.98%` de accuracy). Esta cifra no es una medida de generalización: indica que casi toda imagen tiene un casi-duplicado de su misma clase, lo que invalida una partición aleatoria simple.
3. **Preparación de los Datos:** Agrupamiento con *union-find* de imágenes cercanas **de la misma clase** (`UMBRAL_GRUPOS = 2.25`); se toma el **primer pliegue de `StratifiedGroupKFold` con 5 pliegues** (`semilla = 42`) como partición fija train/validación; normalización a `[0, 1]` y Data Augmentation geométrico (rotación ±10°, traslación ±10%, zoom ±10%, sin volteo horizontal).
4. **Modelado (Etapas E0, A y B):**
   - **E0:** Referencias base de E2 (`E0-MLP` y `E0-CNN-E2`).
   - **Etapa A:** Ablación controlada de 5 técnicas de regularización (una a la vez y combinadas en `ALL`).
   - **Etapa B:** Optimización de hiperparámetros por barrido coordinado (`learning_rate`, capacidad, `dropout_dense`, `l2`, `batch_size`).
5. **Evaluación (Etapas C y D):** Evaluación en el test oficial (`3,244` imágenes) **después de fijar las configuraciones con validación**, con checkpoints verificados por SHA-256, intervalos bootstrap por grupos, auditoría de similitud visual (C.2), explicabilidad con Grad-CAM y LIME (D.1–D.3), robustez ante perturbaciones (D.4) y análisis de sesgos/confusiones (D.5).
6. **Demostración de inferencia (demo académica):** La función `predecir_imagen(modelo, pixeles)` clasifica una imagen aislada `28 × 28` y devuelve la letra y su puntuación; el notebook la muestra sobre ejemplos del test oficial y la acompaña de una matriz de riesgos, límites y mitigaciones. No existe un prototipo desplegado ni listo para uso real.

---

## 4. Fuentes de Datos y Preparación (EDA)

- **Dataset:** *Sign Language MNIST* (`data/raw/sign_mnist_train.csv` y `data/raw/sign_mnist_test.csv`).
- **Variante Propia (Anti-Copia):** Se conservan 10 clases estáticas (`A, B, C, D, E, I, L, M, N, O`), remapeando sus etiquetas originales `[0, 1, 2, 3, 4, 8, 11, 12, 13, 14]` a índices contiguos `0..9`. Se excluyen letras dinámicas (`J, Z`) y se incluyen pares visualmente confusos (`M/N/O/I/A`).
- **Partición Anti-Fuga:**
  - *Train oficial filtrado:* `11,238` imágenes agrupadas en `347` componentes conexas (`0` grupos mixtos entre clases). Cada grupo reúne imágenes visualmente cercanas de la misma clase; son grupos de **similitud visual** y no permiten verificar identidad de captura ni de señante (el dataset no trae identificadores de origen).
  - *Split Train / Validación:* primer pliegue de `StratifiedGroupKFold` (5 pliegues, `semilla = 42`), usado como partición fija: `8,881` imágenes (`79.0%`) para entrenamiento y `2,357` (`21.0%`) para validación agrupada. Ningún grupo cruza la partición. Al mover bloques completos de casi-duplicados, algunas clases varían su proporción en validación (ej. `A` `24.8%`, `B` `1.8%`), lo que justifica evaluar con **F1 macro**.
  - *Test oficial filtrado:* `3,244` imágenes (`155` grupos). Las configuraciones de ambas arquitecturas se fijan **solo con la validación agrupada** y el test se usa después, en las Etapas C y D. Sin embargo, el equipo ya había explorado este test en versiones previas del trabajo, por lo que es un **benchmark conocido**: sus resultados no constituyen una evaluación completamente independiente.

---

## 5. Desarrollo de Modelos, Regularización y Optimización

> En esta sección, "F1 val" es la **media ± DE de tres corridas (semillas `50, 7, 54`) sobre un mismo pliegue agrupado**. La DE refleja la variación entre semillas en esa partición; no son resultados de cinco pliegues independientes.

### 5.1 Etapa E0 — Referencias Base
- `E0-MLP` (`101,770` parámetros): F1 val `0.7149 ± 0.0374` · brecha `+0.2921`.
- `E0-CNN-E2` (`693,962` parámetros): F1 val `0.7026 ± 0.0072` · brecha `+0.2656`.

### 5.2 Etapa A — Impacto de la Regularización (Regla de Aceptación Fijada Previamente)
Una técnica se conserva si mejora el F1 macro medio de validación en más de `1 DE` de `BASE`, o si reduce la brecha sin caer más de `0.5 pp` en F1:
- **MLP:** Ninguna técnica (`ES, DO, L2, BN, DA`) superó la regla de aceptación; la pérdida de topología espacial tras `Flatten` hace que restringir capacidad/entradas degrade el ajuste (`A-MLP-ALL` conservó la configuración base con F1 `0.7149`).
- **CNN (2 bloques):** Todas las técnicas (`ES, DO, L2, BN, DA`) pasaron la regla. Al combinarlas en `A-CNN-ALL`, el F1 val subió de `0.8487 ± 0.0212` (`BASE`) a **`0.8892 ± 0.0451`** y la brecha cayó de `0.1513` a **`0.0587`**.

### 5.3 Etapa B — Optimización de Hiperparámetros (Grid Search 1-D)
- **MLP:** Mantuvo `learning_rate=0.001`, `neuronas=128`, `dropout_dense=0.0`, `l2=0.0`, `batch_size=64`.
- **CNN:** Reducir los filtros de `(32, 64)` a **`(16, 32)`** elevó el F1 val a **`0.9517 ± 0.0118`** (brecha `0.0380`) reduciendo los parámetros a la mitad (`109,146` vs `225,034`). Se mantuvieron `lr=0.001` (aunque `0.0003` obtuvo `0.9307`, no superó la DE del vigente `0.0451`), `dropout_conv=0.3`, `dropout_dense=0.5`, `l2=1e-4`, `batchnorm=True`, `aumentacion=True`, `early_stopping=True` y `batch_size=64`.

---

## 6. Evaluación de Resultados y Auditoría (Etapas C y D)

### 6.1 Comparación Final en Test Oficial (`3,244` imágenes, 3 semillas)

| Métrica | CNN Final (`(16,32)` + Reg.) | MLP Final (`BASE`) |
| :--- | :---: | :---: |
| **Accuracy Test** | **0.9908 ± 0.0046** | 0.8660 ± 0.0059 |
| **Precision Macro Test** | **0.9912 ± 0.0034** | 0.8600 ± 0.0113 |
| **Recall Macro Test** | **0.9897 ± 0.0045** | 0.8578 ± 0.0077 |
| **F1 Macro Test** | **0.9901 ± 0.0042** | 0.8549 ± 0.0093 |
| **ROC-AUC OvR Macro** | **1.0000 ± 0.0000** | 0.9825 ± 0.0010 |
| **F1 Macro Validación Agrupada** (3 corridas, mismo pliegue) | **0.9517 ± 0.0118** | 0.7149 ± 0.0374 |
| **Parámetros** | 109,146 | 101,770 |
| **Tiempo de Entrenamiento** | 31.2 ± 8.2 s | 24.3 ± 0.1 s |
| **Latencia de Inferencia** | 0.0318 ms/img | 0.0304 ms/img |

### 6.2 Hallazgos Críticos de Auditoría
- **¿Por qué Test supera a Validación? (Auditoría C.2):** El `80.70%` del test oficial posee un vecino en entrenamiento bajo el umbral tolerante (±3 px), frente a `57.53%` en validación agrupada (`1-NN tolerante`: `0.9840` en test vs `0.7713` en validación).
- **Explicabilidad (Grad-CAM y LIME):** Grad-CAM (`3,238/3,244` mapas válidos) muestra activación enfocada en la silueta de la mano, aunque la letra `D` presenta mayor fracción media en el borde de 4 px (`0.726` vs referencia uniforme `0.490`). En LIME (10 ejemplos), la CNN concentra menos peso en el borde (`0.335`) que la MLP (`0.388`).
- **Robustez (D.4, semilla 50):** Ante rotaciones (`±15°`) la CNN retiene F1 `0.9456`/`0.9424` (MLP cae a `0.6515`/`0.6064`) y ante desplazamiento de `4 px` la CNN mantiene `0.7820` frente a `0.2046` de la MLP. Bajo ruido gaussiano fuerte (`σ=0.10`), la CNN cae más (`0.8101`) que la MLP (`0.8343`), identificando una oportunidad de mejora mediante ruido en Data Augmentation.
- **Análisis de Errores (D.5, semilla 50):** La CNN solo comete `19` errores en `3,244` imágenes, concentrados en **`N→M (15)`**, `N→A (2)` y `D→L (2)` (debido a la similitud morfológica entre `N` y `M` en `28×28` px). La MLP comete errores frecuentes en `M→E (58)`, `O→N (41)`, `I→N (32)`, `N→I (29)` y `N→O (22)`.

---

## 7. Trazabilidad de Decisiones y Cambios

| Código | Decisión / Cambio | Justificación Técnica | Evidencia / Impacto |
| :--- | :--- | :--- | :--- |
| **D-06-R1** | Partición agrupada con `UMBRAL_GRUPOS = 2.25` | Evitar fuga de casi-duplicados entre train y validación | 347 grupos; sensibilidad probada en 7 umbrales (`1.0` a `2.5`) |
| **D-08** | Data Augmentation sin volteo horizontal | Voltear una mano derecha la convierte en izquierda (cambia la seña) | Mejora individual de CNN en Etapa A: `+2.97 pp` de F1 |
| **D-09** | Barrido coordinado 1-D con regla de `1 DE` | Evitar cambios sin significancia estadística frente a la variación entre semillas | Fijó `filtros=(16, 32)` y mantuvo hiperparámetros estables |
| **D-11** | CNN de 2 bloques convolucionales + BN + DO + L2 | Extraer jerarquía espacial 2D con menor costo paramétrico que `CNN-E2` | Redujo parámetros de `693,962` a `109,146` y elevó F1 test a `0.9901` |
| **SHA-256** | Registro y verificación de checkpoints | Garantizar que la Etapa C evalúa exactamente los pesos seleccionados en B | `f1_val` recalculado coincide exactamente con el registro |

---

## 8. Conclusiones, Limitaciones y Recomendaciones para el Negocio

- **Conclusión Principal:** La **CNN optimizada `(16, 32)`** es la arquitectura ganadora, superando a la MLP en F1 macro de test (`0.9901` vs `0.8549`), validación agrupada (`0.9517` vs `0.7149`) y robustez geométrica, con prácticamente el mismo número de parámetros (`109k` vs `101k`) y latencia (`0.03 ms/img`).
- **Limitaciones:** (1) El dataset está acotado a 10 letras estáticas en `28 × 28` px sin identificadores de señante; (2) el test oficial presenta alta similitud visual con train (`80.7%`) y ya era conocido por el equipo, por lo que no es una evaluación completamente independiente; (3) la comparación se apoya en un único pliegue agrupado y tres corridas; (4) sensibilidad de la CNN a ruido gaussiano fuerte (`σ=0.10`); (5) la inferencia se demuestra en un entorno académico, sin despliegue.
- **Recomendaciones:**
  1. Incorporar ruido gaussiano y variaciones de brillo controladas en Data Augmentation (validando antes en partición limpia y perturbada).
  2. Evaluar con nuevos señantes, cámaras y fondos intercambiables (manteniendo la mano fija) para descartar atajos de fondo en letras como `D`.
  3. Para escalar a **Lengua de Señas Chilena (LSCh)** o alfabeto completo con señas dinámicas, recolectar datos propios con consentimiento y usar modelos espacio-temporales.

---

## 9. Estructura del Repositorio

```text
ET_TAML/
├── data/
│   └── raw/                                                 # Datos oficiales (Sign Language MNIST)
│       ├── sign_mnist_train.csv
│       └── sign_mnist_test.csv
├── notebooks/
│   └── TLY1102_EFT.ipynb                                    # Notebook principal con salidas guardadas
├── models/                                                  # ⚠️ NO incluida en GitHub (se crea al ejecutar)
│   └── eft_v1/                                              # Checkpoints Keras nombrados por su SHA-256
├── outputs/                                                 # ⚠️ NO incluida en GitHub (se crea al ejecutar)
│   └── eft_v1/
│       ├── entorno.json                                     # Versiones y firma del protocolo
│       ├── particion.npz                                    # Índices de la partición agrupada
│       ├── sensibilidad_umbral_<firma>.csv                  # Barrido de UMBRAL_GRUPOS
│       └── historiales/                                     # Historiales de entrenamiento (JSON)
├── images/                                                  # Imágenes de referencia del alfabeto ASL
│   ├── american_sign_language.PNG
│   ├── amer_sign2.png
│   └── amer_sign3.png
├── Presentacion_TLY1102_EFT 
└── README.md                                                # Informe técnico (este documento)
```

> [!WARNING]
> **Las carpetas `models/` y `outputs/` no se suben al repositorio.**
> Con sus archivos (34 checkpoints `.keras`, unos 80 MB en total, más los resultados) el repositorio excede el límite de peso de GitHub. Además, Git no guarda carpetas vacías, así que tampoco pueden subirse sin contenido.
>
> **No hace falta crearlas a mano:** al ejecutar el notebook, la celda de configuración crea automáticamente `models/eft_v1/`, `outputs/eft_v1/` y `outputs/eft_v1/historiales/`, y guarda ahí los checkpoints, tablas e historiales. Como no hay corridas guardadas, la primera ejecución **vuelve a entrenar todos los modelos**. Tarda más que reutilizar resultados, y las cifras pueden variar levemente respecto de las que muestra este README.
>
> Los valores reportados en este documento provienen de las **salidas guardadas dentro del notebook** (ejecución en Colab), que sí se incluyen en el repositorio.

Las demás tablas que escribe el notebook (`experimentos.csv`, `resultados_test.csv`, `bootstrap_test.csv`, `robustez.csv`, `por_clase.csv`, `comparacion_final.csv`, figuras de Grad-CAM/LIME, etc.) se generan en `outputs/eft_v1/` al ejecutarlo; los valores reportados en este README provienen de las salidas guardadas dentro del propio notebook (ejecución en Colab).

---

## 10. Instrucciones de Reproducibilidad

1. Ubicarse en la raíz del proyecto (`ET_TAML/`) y dejar los dos CSV en `data/raw/` (el notebook también los acepta junto al cuaderno o en la raíz).
2. Dependencias: el notebook instala automáticamente las que falten. Para instalarlas a mano:
   ```bash
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn scikit-image lime ipython
   ```
3. Ejecutar [`notebooks/TLY1102_EFT.ipynb`](notebooks/TLY1102_EFT.ipynb) de arriba hacia abajo, en Jupyter desde la raíz del proyecto o en Google Colab con GPU. En Colab, si no encuentra los CSV, el cuaderno pide subirlos y los guarda en `data/raw/`.
4. **Reutilización de resultados:** al clonar desde GitHub no vienen `models/` ni `outputs/` (ver el aviso de la §9), así que la primera ejecución entrena todo desde cero; mantener `EJECUTAR_BUSQUEDA = True`. En ejecuciones posteriores, con `EJECUTAR_BUSQUEDA = True` (valor por defecto), cada corrida se entrena o se reutiliza desde `outputs/eft_v1/` y `models/eft_v1/` **solo si su firma coincide** (datos, partición, código de entrenamiento y versiones de TensorFlow/Keras/NumPy/scikit-learn, sistema y dispositivos). Si la firma no coincide —por ejemplo, en un entorno distinto al de Colab— las corridas se vuelven a entrenar y los números pueden variar levemente. Con `EJECUTAR_BUSQUEDA = False` el notebook exige corridas compatibles ya guardadas.
