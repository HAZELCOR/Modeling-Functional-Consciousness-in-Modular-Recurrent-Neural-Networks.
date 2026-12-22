# H7 | RStudio | Etapa D00: auditoria de fuentes, SIN inferencia ni figuras.
# No modifica archivos originales ni sobrescribe resultados existentes.
options(stringsAsFactors = FALSE, scipen = 999)

base <- file.path(path.expand('~'), 'Downloads', 'Proyecto_IEEE_Final',
                  '04_Respaldos', 'Proyecto_IEEE', '02_Data', 'H7')
entrada <- file.path(base, 'Resultados_Python')
salida <- file.path(base, 'Resultados_R')

if (!dir.exists(entrada)) stop('No existe Resultados_Python: ', entrada)
if (!dir.exists(salida)) stop('No existe Resultados_R: ', salida,
                              '\nNo se crean carpetas automaticamente.')

# El inventario cubre archivos regulares de ambos directorios, sin subdirectorios.
archivos <- c(list.files(entrada, full.names = TRUE, all.files = FALSE),
              list.files(salida, full.names = TRUE, all.files = FALSE))
archivos <- archivos[file.info(archivos)$isdir %in% FALSE]
archivos <- sort(normalizePath(archivos, winslash = '/', mustWork = TRUE))
if (!length(archivos)) stop('No hay archivos que auditar.')

# Lectura de cabeceras sin cambiar los datos y sin inferir significado cientifico.
# read.csv usa check.names=FALSE para preservar nombres originales.
leer_cabecera <- function(ruta) {
  tryCatch(names(utils::read.csv(ruta, nrows = 0, check.names = FALSE,
                                  fileEncoding = 'UTF-8-BOM')),
           error = function(e) structure(character(), error = conditionMessage(e)))
}
contar_registros <- function(ruta) {
  # Numero de filas de datos CSV, sin cargar matrices grandes en memoria.
  con <- file(ruta, open = 'rt')
  on.exit(close(con), add = TRUE)
  n <- 0L
  repeat {
    bloque <- readLines(con, n = 10000L, warn = FALSE)
    if (!length(bloque)) break
    n <- n + length(bloque)
  }
  max(0L, n - 1L)
}

info <- file.info(archivos)
md5 <- unname(tools::md5sum(archivos))
# SHA-256 en macOS (shasum), con fallback a openssl si esta disponible.
sha256 <- function(ruta) {
  if (nzchar(Sys.which('shasum'))) {
    r <- suppressWarnings(system2('shasum', c('-a', '256', shQuote(ruta)),
                                  stdout = TRUE, stderr = FALSE))
    if (length(r) && grepl('^[0-9a-fA-F]{64} ', r[1]))
      return(sub(' .*$', '', r[1]))
  }
  if (requireNamespace('openssl', quietly = TRUE)) {
    con <- file(ruta, 'rb'); on.exit(close(con), add = TRUE)
    return(as.character(openssl::sha256(con)))
  }
  NA_character_
}

inventario <- data.frame(
  carpeta = basename(dirname(archivos)),
  archivo = basename(archivos),
  extension = tolower(tools::file_ext(archivos)),
  bytes = as.numeric(info$size),
  md5 = md5,
  sha256 = vapply(archivos, sha256, character(1)),
  filas_fisicas_datos = NA_integer_,
  columnas = NA_integer_,
  estado_lectura = 'no_aplica',
  stringsAsFactors = FALSE
)
variables <- list()
for (i in seq_along(archivos)) {
  if (inventario$extension[i] != 'csv') next
  cab <- leer_cabecera(archivos[i])
  error <- attr(cab, 'error')
  if (!is.null(error)) {
    inventario$estado_lectura[i] <- paste0('error_cabecera: ', error)
    next
  }
  inventario$columnas[i] <- length(cab)
  inventario$filas_fisicas_datos[i] <- tryCatch(contar_registros(archivos[i]),
    error = function(e) NA_integer_)
  inventario$estado_lectura[i] <- if (anyDuplicated(cab))
    'cabeceras_duplicadas' else 'cabecera_leida'
  variables[[length(variables) + 1L]] <- data.frame(
    carpeta = inventario$carpeta[i], archivo = inventario$archivo[i],
    posicion = seq_along(cab), variable = cab,
    significado_cientifico = 'PENDIENTE_DE_VALIDACION',
    unidad = 'PENDIENTE_DE_VALIDACION', stringsAsFactors = FALSE)
}
diccionario <- if (length(variables)) do.call(rbind, variables) else
  data.frame(carpeta=character(), archivo=character(), posicion=integer(),
             variable=character(), significado_cientifico=character(), unidad=character())

# Escritura atomica en la misma carpeta; se rehusa sobrescribir cualquier salida.
objetivos <- file.path(salida, c('H7_R_D00_inventario_fuentes.csv',
                                 'H7_R_D01_diccionario_variables.csv'))
if (any(file.exists(objetivos))) stop('Ya existe una salida; no se sobrescribe: ',
                                      paste(objetivos[file.exists(objetivos)], collapse=', '))
# Los dos destinos se verifican antes de escribir; se limpian si falla la escritura.
creados <- character()
tryCatch({
  utils::write.csv(inventario, objetivos[1], row.names=FALSE, na='')
  creados <- c(creados, objetivos[1])
  utils::write.csv(diccionario, objetivos[2], row.names=FALSE, na='')
  creados <- c(creados, objetivos[2])
}, error=function(e) {
  if (length(creados)) unlink(creados)
  stop(e)
})
cat('AUDITORIA H7 D00 FINALIZADA\n',
    'Archivos inspeccionados: ', nrow(inventario), '\n',
    'Archivos CSV: ', sum(inventario$extension=='csv'), '\n',
    'Variables documentadas: ', nrow(diccionario), '\n',
    'Salidas: ', paste(objetivos, collapse=' | '), '\n', sep='')
cat('AVISO: filas_fisicas_datos cuenta lineas, no registros CSV multilínea.\n')
cat('AVISO: D00 inspecciona estructura; NO valida aun contenido, claves, nulos ni unidades.\n')
