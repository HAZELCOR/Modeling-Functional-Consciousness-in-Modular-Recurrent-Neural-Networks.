# H7 | RStudio | D02 - Auditoria de integridad estructural de CSV
# SOLO AUDITORIA. No realiza estadistica descriptiva cientifica, inferencia ni figuras.
# No modifica las fuentes y no sobrescribe archivos existentes.
# R base; compatible con macOS. Ejecutar con Source en RStudio.
options(stringsAsFactors = FALSE, scipen = 999)

base <- file.path(path.expand('~'), 'Downloads', 'Proyecto_IEEE_Final',
                  '04_Respaldos', 'Proyecto_IEEE', '02_Data', 'H7')
python_dir <- file.path(base, 'Resultados_Python')
r_dir <- file.path(base, 'Resultados_R')
for (d in c(python_dir, r_dir)) if (!dir.exists(d)) stop('Carpeta inexistente: ', d)

# D00 es el contrato de entradas: evita incorporar inadvertidamente nuevas salidas.
d00 <- file.path(r_dir, 'H7_R_D00_inventario_fuentes.csv')
d01 <- file.path(r_dir, 'H7_R_D01_diccionario_variables.csv')
if (!file.exists(d00) || !file.exists(d01)) stop('Faltan los CSV D00/D01 de auditoria previa.')
inventario <- utils::read.csv(d00, check.names = FALSE, stringsAsFactors = FALSE,
                             fileEncoding = 'UTF-8-BOM', na.strings = c(''))
diccionario <- utils::read.csv(d01, check.names = FALSE, stringsAsFactors = FALSE,
                              fileEncoding = 'UTF-8-BOM', na.strings = c(''))
campos_d00 <- c('carpeta','archivo','extension','bytes','sha256','filas_fisicas_datos','columnas')
if (!all(campos_d00 %in% names(inventario))) stop('D00 carece de campos obligatorios.')
if (!all(c('carpeta','archivo','posicion','variable') %in% names(diccionario)))
  stop('D01 carece de campos obligatorios.')
if (anyDuplicated(paste(inventario$carpeta, inventario$archivo, sep='\r')))
  stop('D00 tiene identificadores de archivo duplicados.')

objetivos <- file.path(r_dir, c('H7_R_D02_integridad_archivos.csv',
                                'H7_R_D03_perfil_variables.csv',
                                'H7_R_D04_claves_candidatas.csv',
                                'H7_R_D05_incidentes_integridad.csv'))
if (any(file.exists(objetivos))) stop('No se sobrescriben salidas existentes: ',
  paste(basename(objetivos[file.exists(objetivos)]), collapse=', '))

# Los valores se importan como texto para no destruir identificadores, ceros iniciales
# ni convertir silenciosamente decimales; las pruebas numericas son solo diagnosticas.
# El archivo se lee con el parser CSV de R, NO contando lineas fisicas.
leer_csv <- function(ruta) {
  avisos <- character()
  x <- withCallingHandlers(
    utils::read.csv(ruta, header=TRUE, check.names=FALSE,
      colClasses='character', stringsAsFactors=FALSE, na.strings=NULL,
      strip.white=FALSE, fileEncoding='UTF-8-BOM', fill=FALSE,
      blank.lines.skip=FALSE, comment.char='', quote='"'),
    warning=function(w) { avisos <<- c(avisos, conditionMessage(w)); invokeRestart('muffleWarning') })
  list(datos=x, avisos=unique(avisos))
}
sha256 <- function(ruta) {
  exe <- Sys.which('shasum')
  if (!nzchar(exe)) return(NA_character_)
  z <- suppressWarnings(system2(exe, c('-a','256',shQuote(ruta)), stdout=TRUE, stderr=FALSE))
  if (!length(z) || !grepl('^[[:xdigit:]]{64} ',z[1])) return(NA_character_)
  tolower(sub(' .*$', '', z[1]))
}
normalizar_vacio <- function(x) is.na(x) | trimws(x) == ''
resumen_archivos <- list(); perfiles <- list(); claves <- list(); incidentes <- list()
inc <- function(archivo, severidad, codigo, detalle) {
  incidentes[[length(incidentes)+1L]] <<- data.frame(
    archivo=archivo, severidad=severidad, codigo=codigo, detalle=as.character(detalle))
}
# Lista de claves candidatas: exploratoria, no se impone como clave cientifica.
patron_clave <- '(config|semilla|seed|contraste|variante|agreg|peso|phi0|region|condicion|metodo|hipotesis|nivel|replica|id$)'

filas_csv <- which(tolower(inventario$extension)=='csv' &
                     inventario$carpeta %in% c('Resultados_Python','Resultados_R'))
if (!length(filas_csv)) stop('D00 no contiene CSV para analizar.')
for (i in filas_csv) {
  carpeta <- inventario$carpeta[i]; nombre <- inventario$archivo[i]
  ruta <- file.path(if (carpeta=='Resultados_Python') python_dir else r_dir, nombre)
  identificador <- paste(carpeta,nombre,sep='/')
  cat('Auditando: ', identificador, '\n', sep='')
  existe <- file.exists(ruta)
  bytes <- if (existe) as.numeric(file.info(ruta)$size) else NA_real_
  hash <- if (existe) sha256(ruta) else NA_character_
  hash_esperado <- tolower(as.character(inventario$sha256[i]))
  hash_estado <- if (!existe) 'archivo_ausente' else if (is.na(hash))
    'sha256_no_disponible' else if (is.na(hash_esperado) || !nzchar(hash_esperado))
    'sha256_D00_ausente' else if (identical(hash,hash_esperado)) 'coincide' else 'DIFERENTE'
  if (hash_estado!='coincide') inc(identificador,'ALERTA','SHA256',hash_estado)
  if (!existe) {
    resumen_archivos[[length(resumen_archivos)+1L]] <- data.frame(
      carpeta=carpeta, archivo=nombre, estado='ERROR_ARCHIVO_AUSENTE',
      filas_reales=NA_integer_, columnas_reales=NA_integer_,
      filas_fisicas_D00=inventario$filas_fisicas_datos[i],
      columnas_D00=inventario$columnas[i], bytes_actuales=bytes,
      sha256_actual=hash, sha256_estado=hash_estado, avisos_lectura='',
      filas_duplicadas_completas=NA_integer_, columnas_nombre_duplicado=NA_integer_)
    next
  }
  leido <- tryCatch(leer_csv(ruta), error=function(e) e)
  if (inherits(leido,'error')) {
    inc(identificador,'ERROR','LECTURA_CSV',conditionMessage(leido))
    resumen_archivos[[length(resumen_archivos)+1L]] <- data.frame(
      carpeta=carpeta, archivo=nombre, estado='ERROR_LECTURA',
      filas_reales=NA_integer_, columnas_reales=NA_integer_,
      filas_fisicas_D00=inventario$filas_fisicas_datos[i],
      columnas_D00=inventario$columnas[i], bytes_actuales=bytes,
      sha256_actual=hash, sha256_estado=hash_estado, avisos_lectura=conditionMessage(leido),
      filas_duplicadas_completas=NA_integer_, columnas_nombre_duplicado=NA_integer_)
    next
  }
  d <- leido$datos; nr <- nrow(d); nc <- ncol(d)
  duplicados_nombres <- sum(duplicated(names(d)))
  # Duplicados completos: diagnostico; NO implican error cientifico por si solos.
  duplicados_filas <- sum(duplicated(d))
  estado <- if (length(leido$avisos)) 'REVISAR_ADVERTENCIAS' else 'LEIDO'
  if (length(leido$avisos)) inc(identificador,'ALERTA','ADVERTENCIA_PARSER',
                               paste(leido$avisos,collapse=' | '))
  if (duplicados_nombres) inc(identificador,'ERROR','COLUMNAS_DUPLICADAS',duplicados_nombres)
  if (!is.na(inventario$columnas[i]) && nc!=inventario$columnas[i])
    inc(identificador,'ERROR','COLUMNAS_VS_D00',paste(nc,inventario$columnas[i],sep=' / '))
  # La diferencia con D00 puede ser legitima si hay campos CSV multilinea.
  if (!is.na(inventario$filas_fisicas_datos[i]) && nr!=inventario$filas_fisicas_datos[i])
    inc(identificador,'REVISAR','FILAS_VS_LINEAS_FISICAS',
        paste('registros=',nr,'; lineas_D00=',inventario$filas_fisicas_datos[i]))
  if (duplicados_filas) inc(identificador,'REVISAR','FILAS_IDENTICAS',duplicados_filas)
  dvars <- diccionario[diccionario$carpeta==carpeta & diccionario$archivo==nombre, ,drop=FALSE]
  if (nrow(dvars)!=nc || !identical(as.character(dvars$variable[order(dvars$posicion)]), names(d)))
    inc(identificador,'ERROR','DICCIONARIO_D01','Columnas no coinciden con D01 en orden/nombre')
  resumen_archivos[[length(resumen_archivos)+1L]] <- data.frame(
    carpeta=carpeta, archivo=nombre, estado=estado, filas_reales=nr,
    columnas_reales=nc, filas_fisicas_D00=inventario$filas_fisicas_datos[i],
    columnas_D00=inventario$columnas[i], bytes_actuales=bytes,
    sha256_actual=hash, sha256_estado=hash_estado,
    avisos_lectura=paste(leido$avisos,collapse=' | '),
    filas_duplicadas_completas=duplicados_filas, columnas_nombre_duplicado=duplicados_nombres)
  if (!nc) next
  for (j in seq_len(nc)) {
    v <- d[[j]]; vac <- normalizar_vacio(v)
    vv <- v[!vac]
    num <- suppressWarnings(as.numeric(vv))
    nnum <- sum(!is.na(num) & is.finite(num))
    # Sin asignar tipo: porcentajes, comas decimales y fechas necesitan definicion cientifica.
    perfiles[[length(perfiles)+1L]] <- data.frame(
      carpeta=carpeta, archivo=nombre, posicion=j, variable=names(d)[j],
      n_filas=nr, n_vacios=sum(vac), n_no_vacios=length(vv),
      n_distintos_no_vacios=length(unique(vv)),
      n_convertibles_num_finitos=nnum,
      proporcion_convertible_num=if(length(vv)) nnum/length(vv) else NA_real_,
      n_tokens_NA_literales=sum(toupper(trimws(vv)) %in% c('NA','N/A','NULL','NAN')),
      longitud_maxima=if(length(vv)) max(nchar(vv,type='chars',allowNA=TRUE),na.rm=TRUE) else 0L,
      ejemplo_1=if(length(vv)) substr(vv[1],1,100) else '',
      ejemplo_2=if(length(vv)>1) substr(vv[2],1,100) else '')
  }
  # Evaluacion de unicidad por columna; no determina automaticamente claves compuestas.
  candidatos <- grep(patron_clave, names(d), ignore.case=TRUE, perl=TRUE)
  for (j in candidatos) {
    v <- d[[j]]; valido <- !normalizar_vacio(v)
    claves[[length(claves)+1L]] <- data.frame(
      carpeta=carpeta, archivo=nombre, variable=names(d)[j],
      n_filas=nr, n_valores_presentes=sum(valido),
      n_valores_unicos=length(unique(v[valido])),
      n_repetidos_entre_presentes=sum(duplicated(v[valido])),
      n_vacios=sum(!valido),
      clave_unica_posible=nr>0 && all(valido) && !anyDuplicated(v))
  }
  rm(d,leido); invisible(gc(verbose=FALSE))
}

armar <- function(x, vacio) if(length(x)) do.call(rbind,x) else vacio
arch <- armar(resumen_archivos,data.frame(carpeta=character(),archivo=character(),estado=character(),
 filas_reales=integer(),columnas_reales=integer(),filas_fisicas_D00=integer(),
 columnas_D00=integer(),bytes_actuales=numeric(),sha256_actual=character(),
 sha256_estado=character(),avisos_lectura=character(),filas_duplicadas_completas=integer(),
 columnas_nombre_duplicado=integer()))
perf <- armar(perfiles,data.frame(carpeta=character(),archivo=character(),posicion=integer(),
 variable=character(),n_filas=integer(),n_vacios=integer(),n_no_vacios=integer(),
 n_distintos_no_vacios=integer(),n_convertibles_num_finitos=integer(),
 proporcion_convertible_num=numeric(),n_tokens_NA_literales=integer(),
 longitud_maxima=integer(),ejemplo_1=character(),ejemplo_2=character()))
key <- armar(claves,data.frame(carpeta=character(),archivo=character(),variable=character(),
 n_filas=integer(),n_valores_presentes=integer(),n_valores_unicos=integer(),
 n_repetidos_entre_presentes=integer(),n_vacios=integer(),clave_unica_posible=logical()))
issues <- armar(incidentes,data.frame(archivo=character(),severidad=character(),
 codigo=character(),detalle=character()))

# Exportacion segura: primero a archivos temporales, luego instalacion sin sobrescribir.
# No borra archivos existentes; si algo falla, los temporales se limpian.
temporales <- vapply(objetivos, function(x) tempfile(pattern=paste0('.',basename(x),'_'),
                                                     tmpdir=r_dir), character(1))
on.exit_dummy <- NULL  # El script es de nivel superior; usamos tryCatch con limpieza.
creados <- character()
tryCatch({
  tablas <- list(arch,perf,key,issues)
  for (k in seq_along(temporales)) utils::write.csv(tablas[[k]],temporales[k],row.names=FALSE,na='')
  if (any(file.exists(objetivos))) stop('Aparecieron salidas existentes durante la ejecucion.')
  for (k in seq_along(objetivos)) {
    if (file.exists(objetivos[k])) stop('Destino ya existe: ',objetivos[k])
    if (!file.rename(temporales[k],objetivos[k])) stop('No se pudo instalar: ',objetivos[k])
    creados <- c(creados,objetivos[k])
  }
},error=function(e){
  if(length(creados)) unlink(creados)
  unlink(temporales[file.exists(temporales)])
  stop(e)
})
unlink(temporales[file.exists(temporales)])
cat('\nH7 D02 TERMINADO\n',
    'CSV auditados: ',nrow(arch),'\n',
    'Variables perfiladas: ',nrow(perf),'\n',
    'Claves candidatas: ',nrow(key),'\n',
    'Incidentes registrados: ',nrow(issues),'\n',
    'Estados SHA256: ',paste(names(table(arch$sha256_estado)),table(arch$sha256_estado),collapse='; '),'\n',
    'Archivos nuevos: ',paste(basename(objetivos),collapse=' | '),'\n',sep='')
cat('ATENCION: las claves y los tipos son candidatos diagnosticos, NO decisiones cientificas.\n')
cat('ATENCION: revisar TODOS los incidentes antes de calcular estadistica descriptiva.\n')
