# H4 — informe de confirmación independiente (semillas 200–219)

## Dictamen
La hipótesis H4 recibe **respaldo confirmatorio según el criterio operacional preestablecido**: las cuatro comparaciones unilaterales emparejadas (índice C y exactitud; región central frente a baja y alta) son positivas y significativas después del ajuste de Holm. Esto no demuestra una U invertida matemática estricta, ni extrapolación a otros modelos ni condiciones fisiológicas. **Existe una limitación dinámica importante:** las altas ganancias 3.0–4.0 llevan gran parte de los estados hacia regímenes próximos a saturación; los contrastes son válidos como resultados del modelo computacional, pero la interpretación de una degradación funcional «sin saturación» no está establecida.

## Hipótesis original
«H4. Existe un rango de ganancia excitatoria gE en el que el índice y la exactitud son máximos; fuera de él se degradan (U invertida).»

## Diseño fijado antes de ejecutar
- Semillas nuevas 200–219, n=20, frente a 100–119 usadas anteriormente.
- Ganancias 0.50, 0.75, 1.00, 1.25, 1.50, 3.00, 3.50, 4.00.
- Bandas: baja (0.50, 0.75); central (1.00, 1.25, 1.50); alta (3.00, 3.50, 4.00).
- ModelConfig predeterminado y los módulos originales `cmodel.py` / `experiments.py` sin cambios, ver hashes; 300 entrenamientos, 60 ensayos por amplitud en cada una de diez amplitudes, decodificador reentrenado por condición.
- C = media aritmética de c1–c5; exactitud supraliminal según `experiments.evaluate`.
- Prueba de Wilcoxon unilateral exacta sobre diferencias de banda emparejadas por semilla. Holm para cuatro contrastes; alfa=0.05. IC percentil bootstrap al 95 % de 20 000 remuestreos de semilla con RNG 20261120; tamaño del efecto dz.

## Integridad
160 registros principales (20 × 8) y 1 600 por amplitud (20 × 8 × 10). 160 claves semilla/ganancia únicas, 1 600 claves semilla/ganancia/amplitud únicas, valores C y exactitud finitos. C reconstruido con c1–c5, exactitud principal cotejada con las tres amplitudes más altas; ambas comprobaciones dentro de tolerancia 1e-10. `pci` no se calculó por diseño.

## Medias de 20 semillas

| gE | Media C | Media exactitud |
|---:|---:|---:|
| 0.50 | 0.374653 | 0.256111 |
| 0.75 | 0.486910 | 0.629167 |
| 1.00 | 0.565046 | 0.817778 |
| 1.25 | 0.583856 | 0.780000 |
| 1.50 | 0.588432 | 0.696111 |
| 3.00 | 0.561444 | 0.276111 |
| 3.50 | 0.549426 | 0.263889 |
| 4.00 | 0.539583 | 0.268056 |

Los máximos **descriptivos dentro de la rejilla** son gE=1.50 para C y gE=1.00 para exactitud.

## Inferencia confirmatoria

| Variable | Contraste central − flanco | Diferencia emparejada | IC bootstrap 95 % | p Holm | Positivas / 20 | dz |
|---|---|---:|---|---:|---:|---:|
| C | baja | +0.148330 | [0.136952; 0.159584] | 0.000003815 | 20 | 5.546 |
| C | alta | +0.028960 | [0.015976; 0.043289] | 0.000241280 | 17 | 0.894 |
| Exactitud | baja | +0.321991 | [0.265738; 0.376481] | 0.000003815 | 20 | 2.498 |
| Exactitud | alta | +0.495278 | [0.447778; 0.535650] | 0.000003815 | 20 | 4.756 |

La amplitud del efecto de C en el flanco alto es pequeña en términos absolutos, aunque consistente. La ganancia 3–4 fue elegida tras una etapa exploratoria con semillas diferentes, no después de examinar estas semillas confirmatorias.

## Diagnóstico de saturación independiente (20 semillas)
Se reprodujeron los mismos ensayos de evaluación con `run_trials`, sin cambiar fórmulas ni parámetros. Todos los estados evaluados resultaron finitos.

| gE | Fracción de estados con |x| > 0.9 | Activación terminal media M3 |
|---:|---:|---:|
| 0.50 | 0.000087 | 0.027539 |
| 0.75 | 0.015113 | 0.154716 |
| 1.00 | 0.086904 | 0.685414 |
| 1.25 | 0.171710 | 0.923636 |
| 1.50 | 0.263054 | 0.977111 |
| 3.00 | 0.682360 | 0.998843 |
| 3.50 | 0.736407 | 0.999387 |
| 4.00 | 0.768198 | 0.999611 |

La elevada ocupación de estados cercanos a saturación en el flanco alto es una limitación sustantiva de interpretación. La ausencia de desbordamientos o estados no finitos demuestra estabilidad numérica de estos ensayos, **no ausencia de saturación funcional**. Por construcción, el umbral |x|>0.9 es un indicador diagnóstico, no una definición preestablecida de validez o invalidez de los ensayos. No se descartó ningún resultado por saturación ni se alteró la regla principal.

## Alcance del dictamen
Respaldo **estadístico-operacional** para la presencia de una región central favorable respecto de los dos flancos elegidos, en la arquitectura, ganancias, entrenamiento y evaluación probados. No se prueba estrictamente una forma parabólica ni que ambos máximos ocurran en la misma ganancia (de hecho, difieren). No demostrar una causa biológica de la caída. El uso de un flanco alto cerca de saturación debe aparecer explícito en métodos y discusión del manuscrito, sin ocultarlo. Un nuevo estudio de sensibilidad podría indagar comportamiento fuera de saturación; sería adicional, no condición para reportar esta confirmación.

## Trazabilidad y guardado
- `01_Python`: copiar **solo** `h4_confirmacion_independiente.py`, `h4_auditoria_confirmatoria.py`, `h4_diagnostico_saturacion.py`. No reemplazar `cmodel.py` ni `experiments.py`.
- `02_Data/H4/Resultados_Python/H4_Confirmacion_Independiente`: copiar el contenido de `resultados/`, este informe, el protocolo y la lista de hashes.
- Conservar intactos los CSV originales de H4 y el estudio exploratorio anterior.
