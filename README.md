# Segmentación automática del hígado según Couinaud con U-Net 3D

> Tesis de grado de Ingeniería Biomédica - Universidad Nacional de Córdoba, 2026  
> **Cascaded 2-stage 3D U-Net for Couinaud hepatic segmentation**

Este repositorio contiene el código desarrollado para segmentar automáticamente el hígado y sus ocho segmentos anatómicos según la clasificación de Couinaud a partir de tomografías computadas (CT).

El sistema utiliza una **cascada de dos U-Net 3D**: la primera localiza el hígado y la segunda divide la región hepática en los segmentos I-VIII. El objetivo es explorar una herramienta de apoyo para la planificación quirúrgica hepatobiliar y reducir el trabajo manual necesario para delimitar estas estructuras.

## Publicación asociada

Una versión resumida de este proyecto fue presentada y publicada como artículo completo en el Simposio Argentino de Inteligencia Artificial y Ciencia de Datos (ASAID), en el marco de las 55JAIIO 2026:

**Cascaded 2-stage 3D U-Net for Couinaud hepatic segmentation**  
Lucas Fabricio Velez, Gustavo Nari y Nehuen Gonzalez-Montoro.

- [Leer el paper completo (PDF, 14 páginas)](https://55jaiio.sadio.org.ar/wp-content/uploads/2026/07/114.pdf)
- [Consultar las Memorias de ASAID - 55JAIIO](https://55jaiio.sadio.org.ar/memorias/asaid)

> [!IMPORTANTE]
> Este proyecto es un prototipo de investigación. No es un producto médico validado y no debe utilizarse para diagnóstico, tratamiento ni toma de decisiones clínicas sin revisión de profesionales especializados.

## Cómo funciona

```mermaid
flowchart TD
    A["CT abdominal 3D en NIfTI"] --> B["Ventaneo HU y normalización"]
    B --> C["U-Net 3D: hígado binario"]
    C --> D["CT restringida al hígado"]
    D --> E["U-Net 3D: Couinaud multiclase"]
    E --> F["Fondo + segmentos I-VIII"]
```

| Etapa | Entrada | Salida | Objetivo |
| --- | --- | --- | --- |
| 1. Hígado | CT preprocesada | Máscara binaria | Separar el hígado del resto del volumen abdominal |
| 2. Couinaud | CT restringida por la máscara hepática | Máscara con etiquetas `0-8` | Asignar cada voxel hepático a uno de los ocho segmentos |

La inferencia sobre estudios completos se realiza con **ventanas deslizantes de 32 cortes** y solapamiento configurable. Las predicciones de las ventanas se promedian antes de generar las máscaras finales.

## Datos utilizados

| Fuente | Pacientes | Uso en el proyecto |
| --- | ---: | --- |
| [Colorectal Liver Metastases - TCIA](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) | 197 | Exploración preliminar, conversión DICOM y primeras pruebas 2D |
| [Medical Segmentation Decathlon - Task 08](https://medicaldecathlon.com/) + máscaras de Couinaud de [Tian et al.](https://doi.org/10.1007/978-3-030-32692-0_32) | 193 | Entrenamiento, validación y prueba interna de los modelos finales |
| Hospital Tránsito Cáceres de Allende, Córdoba | 6 | Evaluación externa preliminar |

Los 193 pacientes con máscaras de Couinaud se dividieron de la siguiente manera:

- **32 pacientes** reservados para prueba interna.
- **161 pacientes** utilizados durante el desarrollo del modelo.
  - 145 para entrenamiento.
  - 16 para validación.
- Al generar subvolúmenes de 32 cortes, la partición de desarrollo produjo **234 volúmenes de entrenamiento** y **26 de validación**.

La división se realizó **a nivel de paciente**. Todos los subvolúmenes derivados de un mismo estudio permanecen en una única partición para evitar fuga de información entre entrenamiento y validación.

Los datos médicos y las máscaras clínicas externas no se distribuyen en este repositorio. Quien desee reproducir el entrenamiento debe obtener los conjuntos públicos desde sus fuentes originales y respetar sus condiciones de uso.

## Preprocesamiento

El flujo utilizado en la tesis fue:

1. Conversión y organización de los estudios en formato NIfTI.
2. Asociación de cada CT con su máscara mediante el identificador del paciente.
3. Ventaneo uniforme en el intervalo **[-200, 250] HU**.
4. Normalización de intensidades al intervalo **[0, 1]**.
5. Generación de subvolúmenes de profundidad fija de **32 cortes**.
6. Aplicación de `padding` cuando el volumen no alcanzaba el tamaño requerido y selección de regiones con presencia total o parcial del hígado.
7. División de entrenamiento y validación por paciente.
8. Para los casos clínicos externos: reorientación previa a RAS y posterior inferencia mediante ventanas deslizantes.

También se prepararon experimentos con volúmenes de 40 cortes y *data augmentation* offline -reflexiones, rotaciones de 90°, transformaciones afines, traslaciones y zoom-. Como no produjeron mejoras consistentes y aumentaron el costo computacional, los modelos finales se entrenaron con volúmenes de 32 cortes **sin aumentación de datos**.

Los notebooks de [`preprocessing/notebooks`](preprocessing/notebooks) documentan las exploraciones realizadas. Actualmente requieren adaptar rutas locales y ejecutarse en el orden lógico del procesamiento; todavía no constituyen un pipeline automático de principio a fin.

## Arquitectura y entrenamiento

Ambas etapas utilizan la misma base U-Net 3D:

- Cuatro niveles de *downsampling* y cuatro de *upsampling*.
- Dos convoluciones `3 x 3 x 3` por bloque.
- `MaxPool3D` en el encoder y convoluciones transpuestas `2 x 2 x 2` en el decoder.
- *Skip connections* entre niveles equivalentes.
- **16 filtros base**, duplicados en cada nivel descendente.
- **Instance Normalization** y activación ReLU.
- Sin *dropout* en la configuración final.
- Entrada esperada: `[B, 1, D, H, W]`.

### Configuraciones seleccionadas

| Parámetro | Segmentación de hígado | Segmentación de Couinaud |
| --- | --- | --- |
| Canales de salida | 1: logit/probabilidad de hígado; fondo implícito | 9: fondo + segmentos I-VIII |
| *Batch size* | 1 | 1 |
| Optimizador | Adam | Adam |
| *Learning rate* | `1e-4` | `1e-4` |
| Pérdida | `BCEWithLogitsLoss` con `pos_weight` | Cross-Entropy ponderada + Generalized Dice, proporción 1:1 |
| Normalización | Instance Normalization | Instance Normalization |
| Épocas máximas | 300 | 300 |
| Paciencia | 30 | 15 |
| Filtros base | 16 | 16 |
| Semilla | 42 | 42 |
| Precisión mixta | AMP | AMP |
| *Gradient clipping* | Norma máxima 1.0 | Norma máxima 1.0 |

Los parámetros registrados para cada ejecución pueden consultarse en los archivos `hparams.txt` dentro de [`experiments`](experiments).

Aunque la primera etapa representa dos clases conceptuales -fondo e hígado-, la implementación utiliza un único canal de salida con `BCEWithLogitsLoss`. Después de aplicar `sigmoid`, ese canal expresa la probabilidad de hígado y la probabilidad de fondo queda implícita como `1 - p`. Una formulación con dos canales sería equivalente si se utilizara `softmax` y Cross-Entropy.

## Resultados

### Prueba interna del sistema en cascada

| Tarea | Dice | IoU |
| --- | ---: | ---: |
| Segmentación hepática | **97,63 %** | **95,39 %** |
| Segmentación de Couinaud | **81,56 %** | **70,41 %** |

Para la segmentación de Couinaud, el mejor caso del conjunto interno obtuvo un Dice promedio de **92,67 %** y el caso más difícil obtuvo **67,62 %**.

### Evaluación externa preliminar

El sistema se aplicó sobre seis estudios del Hospital Tránsito Cáceres de Allende. Los tiempos totales de inferencia estuvieron entre **161 y 780 segundos**, según la profundidad del estudio.

Dos casos fueron segmentados manualmente con 3D Slicer para realizar una comparación exploratoria:

| Paciente | Dice hígado | IoU hígado | Dice Couinaud sin fondo | IoU Couinaud sin fondo |
| --- | ---: | ---: | ---: | ---: |
| 3 | 92,97 % | 86,87 % | 65,88 % | 49,99 % |
| 6 | 94,79 % | 90,10 % | 66,70 % | 50,73 % |

Esta evaluación externa es preliminar: solo dos estudios contaron con referencias manuales y estas no fueron producidas mediante un protocolo formal de anotación clínica multiobservador.

## Estructura del repositorio

```text
.
├── experiments/
│   ├── Liver_binary_3D_v3_HP4_splitcorregido/
│   └── multiclass_3D_solohigadomask_v3_HP1_splitcorregido/
├── preprocessing/
│   └── notebooks/
├── src/
│   ├── data/          # Carga y asociación de CT/máscaras
│   ├── inference/     # Inferencia concatenada sobre uno o varios NIfTI
│   ├── models/        # Bloques y arquitectura U-Net 3D
│   └── train/         # Entrenamiento de ambas etapas
└── README.md
```

Los directorios de experimentos incluyen hiperparámetros, curvas por época, tiempos de entrenamiento y métricas agregadas o por archivo. Los checkpoints no están incluidos.

## Instalación

El entorno original de los notebooks utilizó Python 3.10. Se recomienda una GPU NVIDIA con CUDA para entrenamiento e inferencia práctica, aunque el script de inferencia admite CPU.

```bash
git clone https://github.com/velezfabri/PI-Velez-Final.git
cd PI-Velez-Final

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

En Windows PowerShell, la activación es:

```powershell
.venv\Scripts\Activate.ps1
```

Instalá PyTorch con la variante adecuada para tu sistema desde la [guía oficial](https://pytorch.org/get-started/locally/) y luego las dependencias principales:

```bash
python -m pip install numpy nibabel
```

Para ejecutar los notebooks también se utilizan:

```bash
python -m pip install jupyter matplotlib pandas ipywidgets scipy opencv-python
```

> El repositorio todavía no incluye un `requirements.txt` ni registra la versión exacta de PyTorch/CUDA empleada en los experimentos originales.

## Preparación esperada de los datos

Los cargadores actuales esperan pares de CT y máscara cuyos nombres compartan el mismo identificador:

```text
data/32slices/
├── hepaticvessel_001_ventaneo.nii   # CT normalizada
├── hepaticvessel_001.nii            # máscara 0-8
├── hepaticvessel_002_ventaneo_1.nii
├── hepaticvessel_002_1.nii
└── ct_higado_solo/
    ├── hepaticvessel_001_ventaneo.nii
    └── hepaticvessel_002_ventaneo_1.nii
```

Antes de entrenar es necesario modificar las constantes `DATA_DIR`, `CT_DIR` y `MASK_DIR` al comienzo de los scripts de [`src/train`](src/train).

La generación de `ct_higado_solo`, utilizada para entrenar la segunda etapa, no está automatizada en la versión actual del repositorio. Debe documentarse o incorporarse como script antes de considerar el entrenamiento completamente reproducible.

## Entrenamiento

Los imports del proyecto todavía no están empaquetados. Desde la raíz del repositorio, en Linux o macOS, puede exponerse el código con:

Para reproducir la configuración multiclase seleccionada en la tesis, primero ajustá `PATIENCE = 15` en `main_multiclass_3D_solohigado_v3.py`; la copia actual del script conserva el valor 30 de otra ejecución.

```bash
export PYTHONPATH="$PWD/src/data:$PWD/src/models"

python src/train/main_liver_binary_3D_v3.py
python src/train/main_multiclass_3D_solohigado_v3.py
```

En PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src\data;$PWD\src\models"

python src/train/main_liver_binary_3D_v3.py
python src/train/main_multiclass_3D_solohigado_v3.py
```

Cada entrenamiento guarda en `EXPERIMENTOS/<RUN_NAME>/`:

- `best.pth`: mejor checkpoint según validación.
- `last.pth`: último estado disponible.
- `metrics.csv`: evolución por época.
- `hparams.txt`: configuración utilizada.
- `training_time.txt`: duración total.

En un entorno SLURM, `RUN_NAME` toma el valor de `SLURM_JOB_NAME`. Fuera del clúster utiliza el nombre por defecto definido en cada script.

## Inferencia sobre un estudio nuevo

La inferencia requiere **dos checkpoints compatibles** con la arquitectura: uno para hígado y otro para Couinaud. Desde la raíz del repositorio:

```bash
export PYTHONPATH="$PWD/src/models"

python src/inference/concatenado_v3.py \
  --in_path "/ruta/al/estudio.nii.gz" \
  --out_dir "/ruta/a/resultados" \
  --liver_ckpt "/ruta/al/best_liver.pth" \
  --couinaud_ckpt "/ruta/al/best_couinaud.pth" \
  --device cuda \
  --amp \
  --window_mode always \
  --wl -200 --wh 250 --norm 01 \
  --win 32 --stride 8 \
  --mask_couinaud_with_liver
```

Consideraciones importantes:

- `--in_path` puede ser un NIfTI 3D o una carpeta con varios archivos.
- Para un estudio sin preprocesar cuyas intensidades estén en HU, utilizá `--window_mode always`.
- Si el estudio ya fue ventaneado y normalizado, utilizá `--window_mode never` para evitar procesarlo dos veces.
- El script no convierte DICOM a NIfTI ni reorienta automáticamente el estudio. Con `--prefer_oriented` solo busca un archivo previamente creado con sufijo `_orientada`.
- Los estudios con menos de 32 cortes se omiten con la configuración predeterminada.
- Para CPU, utilizá `--device cpu` y omití `--amp`.

La salida principal contiene:

```text
resultados/
├── liver_mask.nii.gz       # máscara binaria del hígado
├── couinaud_pred.nii.gz    # etiquetas 0-8
└── times.txt               # tiempos y estado de la ejecución
```

Opcionalmente pueden guardarse el mapa de probabilidad hepática y la CT restringida al hígado con `--save_liver_prob` y `--save_ct_masked`.

## Estado actual de reproducibilidad

El repositorio permite estudiar la implementación y reconstruir la metodología, pero todavía necesita algunos elementos para ofrecer una ejecución completamente reproducible:

| Elemento | Estado actual |
| --- | --- |
| Arquitectura, carga de datos y entrenamiento | Incluidos |
| Notebooks de preprocesamiento | Incluidos, con rutas locales y ejecución manual |
| Métricas e hiperparámetros de modelos seleccionados | Incluidos |
| Datos de entrenamiento | No incluidos |
| Checkpoints | No incluidos |
| Versiones exactas del entorno | No registradas |
| Pipeline automático de preprocesamiento | No incluido |
| Generación de `ct_higado_solo` | No incluida |
| Evaluación automática del conjunto de prueba | No incluida como script |

Además, deben revisarse tres diferencias antes de reentrenar:

1. El script multiclase actual define paciencia 30, mientras que el experimento seleccionado registra paciencia 15.
2. La ruta predeterminada de inferencia menciona un experimento Couinaud `HP4`, pero los resultados publicados en este repositorio pertenecen a `HP1`.
3. Los scripts de entrenamiento e inferencia conservan rutas absolutas del entorno original del clúster.

Los archivos `hparams.txt` de cada experimento deben considerarse la referencia de la configuración efectivamente registrada.

## Limitaciones

- Los errores de la segmentación hepática pueden propagarse a la etapa multiclase.
- Existe variabilidad entre estudios en contraste, orientación, campo de visión, resolución y espesor de corte.
- El entrenamiento se realizó con un conjunto relativamente acotado de pacientes.
- La evaluación externa completa fue principalmente cualitativa.
- Las máscaras de Couinaud presentan límites geométricos que no siempre reflejan la variabilidad vascular observada en la práctica clínica.
- El sistema no segmenta tumores ni otras lesiones hepáticas.

## Trabajo futuro

- Convertir los notebooks en scripts de preprocesamiento parametrizables.
- Añadir configuración por línea de comandos o archivos YAML.
- Publicar un entorno reproducible y los checkpoints si se decide compartirlos.
- Evaluar validación cruzada y conjuntos clínicos externos anotados por especialistas.
- Incorporar remuestreo espacial, manejo DICOM y control automático de orientación.
- Explorar Attention U-Net, Residual U-Net, UNETR y mayor contexto volumétrico.
- Extender el pipeline a segmentación y localización de lesiones hepáticas.

## Autoría

**Lucas Fabricio Velez** - Proyecto Integrador de Ingeniería Biomédica, Universidad Nacional de Córdoba.

Asesores: Juan Nehuén González Montoro, Valeria Rulloni, Gustavo Nari y Sofía Ortman.

## Cita sugerida

### Artículo ASAID 2026

```text
Velez, L. F., Nari, G. y Gonzalez-Montoro, N. (2026). Cascaded 2-stage 3D U-Net
for Couinaud hepatic segmentation. Simposio Argentino de Inteligencia Artificial
y Ciencia de Datos (ASAID), 55JAIIO.
```

### Proyecto Integrador

```text
Velez, L. F. (2026). Segmentación automática de hígado según los segmentos de
Couinaud, utilizando Deep Learning en imágenes médicas. Proyecto Integrador,
Ingeniería Biomédica, Universidad Nacional de Córdoba.
```
