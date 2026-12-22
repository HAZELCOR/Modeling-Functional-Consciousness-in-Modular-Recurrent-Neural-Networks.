# H4 — Informe científico de exploración ampliada (NO confirmatoria)

## Objeto
Examinar si el índice primario aritmético C muestra una caída fuera del intervalo inicial gE<=2.00, sin modificar las ecuaciones ni el código base. Los resultados del artículo histórico no se utilizaron como datos experimentales.

## Protocolo ejecutado
Seis ganancias adicionales fijadas antes de esta ejecución: 2.25, 2.50, 2.75, 3.00, 3.50 y 4.00. Por cada ganancia: 20 semillas emparejadas (100–119), 300 ensayos de entrenamiento y diez amplitudes con 60 ensayos cada una. Se utilizó la misma implementación `cmodel.py`/`experiments.py` que produjo los CSV originales de H4. El decodificador se reajustó por cada ganancia de acuerdo con la rutina existente. Se conservó gI=1 y el resto de `ModelConfig`.

## Integridad
Se produjeron 120 nuevas combinaciones semilla-ganancia y 1200 registros por amplitud, sin duplicados. La concatenación descriptiva con la rejilla inicial produjo 260 combinaciones (20×13 ganancias). Todos los índices y exactitudes principales son finitos; C coincide con (c1+c2+c3+c4+c5)/5 dentro de la precisión numérica. Ningún resultado antiguo fue sobrescrito.

## Medias principales

| gE | C | Exactitud | Cg | c2 | c3 |
|---:|---:|---:|---:|---:|---:|
|1.50|0.593615|0.690556|0.461157|0.526878|0.119322|
|2.00|0.585547|0.467778|0.279461|0.709793|0.021755|
|2.25|0.579673|0.362222|0.206152|0.753103|0.006814|
|2.50|0.574448|0.326389|0.134910|0.782823|0.002754|
|2.75|0.567803|0.288889|0.064894|0.804251|0.000886|
|3.00|0.561084|0.265833|0.018343|0.820391|0.000132|
|3.50|0.549863|0.250278|0.010967|0.843035|0.000040|
|4.00|0.539743|0.248611|0.021298|0.857989|0.000068|

El máximo descriptivo de C dentro de las 13 ganancias se ubicó en gE=1.50 (0.593615); la media de C en gE=4 fue 0.539743: caída absoluta 0.053871 (relativa 9.075%). La exactitud pasó de 0.690556 a 0.248611 (aproximadamente azar para cuatro clases). Un máximo sobre una rejilla finita no demuestra la localización de un óptimo continuo.

## Consistencia por semilla e inferencia exclusivamente exploratoria
La diferencia emparejada C(1.50)−C(4.00) fue positiva para 20/20 semillas: media 0.053872; IC bootstrap percentil 95% [0.044544, 0.064515] con 20 000 remuestreos y generador inicializado en 20261120; Wilcoxon unilateral exacto p=0.0000009537 **sin corrección por multiplicidad, exploratorio y postselección**. Este valor p NO debe utilizarse como prueba confirmatoria porque las nuevas ganancias se escogieron después de conocer los resultados de la primera rejilla. También son exploratorias todas las otras comparaciones contenidas en `H4_contrastes_exploratorios_NO_confirmatorios.csv`.

## Auditoría de saturación de estados
Se reprodujeron estados de los 600 ensayos de evaluación para cada semilla en seis ganancias seleccionadas (1.50, 2, 2.50, 3, 3.50, 4), reutilizando etiquetas, patrones y ruido de prueba según el código vigente. Los 120 conjuntos de estados fueron finitos.

| gE | Fracción de estados individuales con |x|>0.9 | Activación media terminal de M3 |
|---:|---:|---:|
|1.50|0.25279|0.97467|
|2.00|0.44974|0.99389|
|2.50|0.60104|0.99749|
|3.00|0.68908|0.99874|
|3.50|0.74015|0.99942|
|4.00|0.76985|0.99960|

Estos resultados indican una ocupación creciente de regímenes de actividad cercanos a saturación de las no linealidades y actividad terminal casi máxima de M3. **No prueban una inestabilidad numérica**, porque no se registraron desbordamientos ni valores no finitos; tampoco permiten afirmar que la saturación sea la causa única de la caída funcional. Debido al ruido aditivo, los estados pueden superar el valor absoluto 1 sin implicar necesariamente un error de cálculo.

## Interpretación
Dentro de la rejilla ampliada, C presenta máximo interior y una caída gradual en el flanco alto que el barrido previo no permitía caracterizar. La exactitud muestra una caída sustancial hasta valores compatibles con azar. La ignición c2 sigue aumentando, mientras c3 se aproxima a cero y c4 cae, provocando compensaciones en el promedio aritmético. La evidencia permite decidir que **sí existe fundamento para diseñar un contraste confirmatorio nuevo con semillas independientes**; no permite declarar confirmación actual de H4.

## Regla metodológica para la siguiente etapa
La etapa siguiente, si se aprueba, debe fijar antes de la ejecución los límites y bandas dentro de la rejilla ampliada, la familia de comparaciones, el criterio para ambos desenlaces, las semillas no utilizadas y los controles de saturación. No deben seleccionarse solamente los puntos con las diferencias más favorables ni reutilizar como confirmatorias las 20 semillas exploratorias. Esta entrega se limita a la exploración y su diagnóstico.

## Organización de archivos sugerida
- `01_Python/h4_exploracion_extendida.py`: script para reproducir la ejecución; no reemplaza `cmodel.py` ni `experiments.py`.
- `02_Data/H4/Resultados_Python/H4_Exploracion_Ampliada/`: CSV nuevos, análisis descriptivo, diagnósticos y metadatos.
- `02_Data/H4/experiment_results.csv` y `amplitude_results.csv`: conservar íntegros, sin sobrescribir.
