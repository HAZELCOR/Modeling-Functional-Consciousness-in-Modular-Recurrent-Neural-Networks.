# H4 — protocolo confirmatorio independiente, congelado antes de la ejecución

- Hipótesis literal: «H4. Existe un rango de ganancia excitatoria gE en el que el índice y la exactitud son máximos; fuera de él se degradan (U invertida).»
- Etapa: confirmación nueva posterior a exploración ampliada; los datos previos 100–119 no se incluirán en las pruebas inferenciales.
- Modelo: cmodel.py y experiments.py íntegros; comprobar SHA-256 contra manifiesto de exploración.
- Semillas nuevas: enteros 200–219, 20 semillas independientes.
- Ganancias fijadas: 0.50, 0.75, 1.00, 1.25, 1.50, 3.00, 3.50, 4.00.
- Bandas: baja (0.50, 0.75), central (1.00, 1.25, 1.50), alta (3.00, 3.50, 4.00).
- Otros parámetros: ModelConfig predeterminado con gI=1.0 y todos los demás constantes; entrenamiento 300 y evaluación de 60 por cada una de las diez amplitudes, decodificador reentrenado por condición.
- Variables primarias **conjuntas**: índice C = (c1+c2+c3+c4+c5)/5 y exactitud supraliminal usada en experiments.py. No sustituir C por Cg.
- Unidad experimental: semilla; dentro de cada semilla, calcular la media por banda de C y exactitud.
- Cuatro contrastes dirigidos (emparejados por semilla): C(central)>C(baja), C(central)>C(alta), exactitud(central)>exactitud(baja), exactitud(central)>exactitud(alta).
- Prueba: Wilcoxon unilateral de rangos con signo, método exacto (20 pares no nulos), corrección de Holm en familia de cuatro pruebas, alfa 0.05; si hay ceros, reportar adaptación y no ocultarlos.
- Regla principal: H4 recibe respaldo confirmatorio **operacional** solo si los CUATRO contrastes unilaterales corregidos son significativos y las cuatro diferencias de medias emparejadas son positivas.
- Cuantificar: diferencia media, IC bootstrap percentil al 95% para diferencia por semilla (20 000 remuestreos con generador 20261120), efecto dz = diferencia media/desviación típica de diferencias; recuento de signos positivos.
- Examinar componentes c1–c5, Cg y saturación como resultados secundarios/diagnóstico, nunca para redefinir la regla.
- Precaución: confirmación estadística de diferencias entre bandas no prueba forma matemática parabólica ni generalización fisiológica. Saturación en ganancias 3–4 puede limitar el significado del alto flanco; se reportará sin exclusión post hoc.
- Los criterios anteriores no se modificarán en función de los datos de la ejecución actual.
