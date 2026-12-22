#!/usr/bin/env Rscript
# H7_15 - Validacion independiente de H4 desde los pares, solo base R.
# No modifica resultados anteriores. R >= 4.1 recomendado.
options(stringsAsFactors = FALSE, scipen = 999)
stopifnot(getRversion() >= "4.0.0")
args <- commandArgs(trailingOnly=TRUE)
if (length(args) > 1L) stop("Uso: Rscript H7_15_validacion_independiente_H4.R [ruta_Resultados_Python]")
root <- if (length(args)==1L) normalizePath(args[1], mustWork=TRUE) else {
  cwd <- normalizePath(getwd(), mustWork=TRUE)
  cand <- c(file.path(cwd,"..","02_Data","H7","Resultados_Python"),
            file.path(cwd,"02_Data","H7","Resultados_Python"),cwd)
  good <- cand[file.exists(file.path(cand,"H7_C34_H4_3920_pares_auditoria.csv"))]
  if (!length(good)) stop("No se encontro H7_C34. Pase ruta_Resultados_Python como argumento.")
  normalizePath(good[1],mustWork=TRUE)
}
input <- file.path(root,"H7_C34_H4_3920_pares_auditoria.csv")
ref32 <- file.path(root,"H7_C32_H4_196_contrastes_signflip.csv")
ref33 <- file.path(root,"H7_C33_H4_49_decisiones_metodos.csv")
if (!file.exists(input)) stop("Falta fuente de pares: ",input)
if (!file.exists(ref32) || !file.exists(ref33)) stop("Faltan tablas de referencia C32/C33; no se utilizan para calcular los p.")

# Guardar exclusivamente en la carpeta Resultados_R existente.
out <- file.path(dirname(root), "Resultados_R")

# No crear carpetas nuevas.
if (!dir.exists(out)) {
  stop("ERROR: No existe la carpeta Resultados_R.")
}
files <- file.path(out,c("H7_R01_196_signflip_independiente.csv",
                         "H7_R02_49_decisiones_independientes.csv",
                         "H7_R03_diagnostico_discrepancias.csv",
                         "H7_R04_robustez_descriptiva.csv",
                         "H7_15_informe_validacion.txt"))
if (any(file.exists(files))) stop("No se sobrescriben salidas H7_15 existentes: ",paste(basename(files[file.exists(files)]),collapse=", "))
dat <- read.csv(input,check.names=FALSE,na.strings=c("NA",""),colClasses=c(seed="character"))
ref <- read.csv(ref32,check.names=FALSE,na.strings=c("NA",""))
ref_dec <- read.csv(ref33,check.names=FALSE,na.strings=c("NA",""))
# Normalizar booleanos serializados por Python como True/False.
# R puede leerlos como texto; comparar TRUE con "True" genera falsos desacuerdos.
cols_logicas <- c("H4_wilcoxon_H7_12", "H4_signflip_Holm4", "H4_signflip_Holm196")
for (nm in cols_logicas) {
  if (!nm %in% names(ref_dec)) stop("Falta columna logica en C33: ", nm)
  valores <- toupper(trimws(as.character(ref_dec[[nm]])))
  if (anyNA(valores) || !all(valores %in% c("TRUE", "FALSE"))) {
    stop("Booleanos invalidos en C33: ", nm)
  }
  ref_dec[[nm]] <- valores == "TRUE"
}
required <- c("integration","phi0","aggregation","measure","flank","seed",
              "central","flank_mean","central_minus_flank")
if (!all(required %in% names(dat))) stop("Columnas de pares ausentes: ",paste(setdiff(required,names(dat)),collapse=","))
if (nrow(dat)!=3920L || nrow(ref)!=196L || nrow(ref_dec)!=49L) stop("Dimensiones inesperadas.")
if (anyNA(dat[,c("integration","aggregation","measure","flank","seed","central_minus_flank")])) stop("NA no estructurales en pares.")
if (!all(is.finite(dat$central_minus_flank))) stop("Diferencias no finitas.")
if (max(abs(dat$central-dat$flank_mean-dat$central_minus_flank))>1e-12) stop("Inconsistencia de pares.")
# phi0 se codifica mediante cadena, de modo que NA de ratio sea clave valida.
keyfun <- function(d) paste(d$integration,d$aggregation,ifelse(is.na(d$phi0),"ratio",sprintf("%.10g",d$phi0)),
                            d$measure,d$flank,sep="|")
dat$key <- keyfun(dat)
ref$key <- keyfun(ref)
groups <- split(seq_len(nrow(dat)),dat$key)
if (length(groups)!=196L || any(lengths(groups)!=20L)) stop("No hay 196 grupos de 20 pares.")
if (anyDuplicated(paste(dat$key,dat$seed,sep="|"))) stop("Semillas duplicadas.")
if (!setequal(names(groups),ref$key) || anyDuplicated(ref$key)) stop("Claves incompatibles con C32.")
# Metodo independiente meet-in-the-middle: 2^10 x 2^10 combinaciones por contraste.
bits <- 0:1023
sign10 <- vapply(0:9,function(k) ifelse(bitwAnd(bits,bitwShiftL(1L,k))==0L,1,-1),numeric(1024))
stopifnot(identical(dim(sign10),c(1024L,10L)))
N <- 1048576L
tol <- 1e-12
count_p <- function(x) {
  a <- as.vector(sign10 %*% x[1:10])
  b <- as.vector(sign10 %*% x[11:20])
  obs <- sum(x)
  # Cada fila de la matriz 1024x1024 representa una asignacion unica.
  v <- outer(a,b,"+")
  k2 <- sum(abs(v)>=abs(obs)-tol)
  kg <- sum(v>=obs-tol)
  kl <- sum(v<=obs+tol)
  ks <- sum(abs(v)>=abs(obs)) # diagnostico sin tolerancia
  c(p2=k2/N,pg=kg/N,pl=kl/N,count2=k2,count_strict=ks,
    mean=mean(x),median=median(x),sd=sd(x),npos=sum(x>0),
    nneg=sum(x<0),nzero=sum(x==0),n=N)
}
res <- vector("list",length(groups))
names(res) <- names(groups)
for (i in seq_along(groups)) {
  ix <- groups[[i]]
  x <- dat$central_minus_flank[ix]
  vals <- count_p(x)
  meta <- dat[ix[1],c("integration","aggregation","phi0","measure","flank")]
  res[[i]] <- data.frame(meta,as.list(vals),key=names(groups)[i],check.names=FALSE)
  if (i %% 28L==0L) cat(sprintf("H7_15: %d / 196 contrastes\n",i))
}
result <- do.call(rbind,res)
row.names(result) <- NULL
# Holm por cuatro dentro de configuracion y Holm sobre 196.
config_key <- function(d) paste(d$integration,d$aggregation,ifelse(is.na(d$phi0),"ratio",sprintf("%.10g",d$phi0)),sep="|")
result$config <- config_key(result)
if (length(unique(result$config))!=49L || any(table(result$config)!=4L)) stop("Familias de cuatro invalidas.")
result$p_Holm4 <- NA_real_
for (ix in split(seq_len(nrow(result)),result$config)) result$p_Holm4[ix] <- p.adjust(result$p2[ix],method="holm")
result$p_Holm196 <- p.adjust(result$p2,method="holm")
status <- function(m,p) ifelse(p<0.05 & m>0,"direccion_esperada_significativa",
                         ifelse(p<0.05 & m<0,"inversion_significativa","no_significativa"))
result$status_Holm4 <- status(result$mean,result$p_Holm4)
result$status_Holm196 <- status(result$mean,result$p_Holm196)
# Referencia usada EXCLUSIVAMENTE tras completar el calculo independiente.
rr <- ref[match(result$key,ref$key),]
if (anyNA(rr$key)) stop("Fallo en emparejamiento con referencia.")
result$p_Python <- rr$p_signflip_exact_two_sided
result$p_Holm4_Python <- rr$p_signflip_Holm4
result$p_Holm196_Python <- rr$p_signflip_Holm196
result$delta_p <- result$p2-result$p_Python
result$delta_Holm4 <- result$p_Holm4-result$p_Holm4_Python
result$delta_Holm196 <- result$p_Holm196-result$p_Holm196_Python
result$coincide_estado4 <- result$status_Holm4==rr$status_signflip_Holm4
result$coincide_estado196 <- result$status_Holm196==rr$status_signflip_Holm196
result$empates_rangos_abs <- vapply(groups,function(ix) any(duplicated(abs(dat$central_minus_flank[ix]))),logical(1))[result$key]
# Diagnostico: Wilcoxon R, no sustituye la convencion SciPy exact.
result$p_Wilcoxon_R_aprox <- vapply(groups,function(ix) {
 x<-dat$central_minus_flank[ix]
 suppressWarnings(wilcox.test(x,mu=0,alternative="two.sided",paired=FALSE,exact=FALSE,correct=FALSE)$p.value)
},numeric(1))[result$key]
# Reordenar por referencia para facilitar lectura.
result <- result[match(ref$key,result$key),]
row.names(result) <- NULL
config <- unique(result[,c("integration","aggregation","phi0","config")])
config$H4_signflip_Holm4_R <- vapply(config$config,function(k)
  all(result$status_Holm4[result$config==k]=="direccion_esperada_significativa"),logical(1))
config$H4_signflip_Holm196_R <- vapply(config$config,function(k)
  all(result$status_Holm196[result$config==k]=="direccion_esperada_significativa"),logical(1))
config$H4_Wilcoxon_referencia <- ref_dec$H4_wilcoxon_H7_12[match(config$config,config_key(ref_dec))]
config$H4_signflip_Holm4_Python <- ref_dec$H4_signflip_Holm4[match(config$config,config_key(ref_dec))]
config$H4_signflip_Holm196_Python <- ref_dec$H4_signflip_Holm196[match(config$config,config_key(ref_dec))]
config$coincide_R_Python4 <- config$H4_signflip_Holm4_R==config$H4_signflip_Holm4_Python
config$coincide_R_Python196 <- config$H4_signflip_Holm196_R==config$H4_signflip_Holm196_Python
if (anyNA(config$coincide_R_Python4) || anyNA(config$coincide_R_Python196)) stop("Referencia C33 incompleta.")
diag <- result[,c("integration","aggregation","phi0","measure","flank",
                  "p2","p_Python","delta_p","p_Holm4","p_Holm4_Python",
                  "delta_Holm4","p_Holm196","p_Holm196_Python","delta_Holm196",
                  "coincide_estado4","coincide_estado196","empates_rangos_abs",
                  "p_Wilcoxon_R_aprox","count2","count_strict")]
# Robustez descriptiva: signos, no inferir equivalencia ni usar margen post hoc.
rob <- do.call(rbind,lapply(split(seq_len(nrow(result)),paste(result$aggregation,result$measure,result$flank,sep="|")),function(ix) {
 d<-result[ix,]
 data.frame(aggregation=d$aggregation[1],measure=d$measure[1],flank=d$flank[1],
            n_config=nrow(d),n_positive=sum(d$mean>0),n_negative=sum(d$mean<0),
            n_zero=sum(d$mean==0),min_mean=min(d$mean),max_mean=max(d$mean),
            median_mean=median(d$mean),
            n_positive_significant_Holm4=sum(d$status_Holm4=="direccion_esperada_significativa"),
            n_negative_significant_Holm4=sum(d$status_Holm4=="inversion_significativa"),
            n_positive_significant_Holm196=sum(d$status_Holm196=="direccion_esperada_significativa"),
            n_negative_significant_Holm196=sum(d$status_Holm196=="inversion_significativa"))
}))
row.names(rob) <- NULL
# No generar resultados si hay discrepancia de dimensiones; guardar discrepancias para auditoria.
write.csv(result,files[1],row.names=FALSE,na="")
write.csv(config,files[2],row.names=FALSE,na="")
write.csv(diag,files[3],row.names=FALSE,na="")
write.csv(rob,files[4],row.names=FALSE,na="")
report <- c("H7_15 - VALIDACION INDEPENDIENTE R; ANALISIS EXPLORATORIO",
  paste("Fecha:",format(Sys.time(),"%Y-%m-%d %H:%M:%S %Z")),
  paste("R:",R.version.string),
  paste("Fuente:",normalizePath(input)),
  "Los p se calculan SOLO desde C34; C32 y C33 se usan despues para comparar.",
  "Enumeracion exacta: 1024 x 1024 patrones por contraste; tolerancia 1e-12.",
  paste("Contrastes:",nrow(result),"Pares:",nrow(dat),"Configuraciones:",nrow(config)),
  paste("Max abs delta p:",format(max(abs(result$delta_p)),digits=16)),
  paste("Max abs delta Holm4:",format(max(abs(result$delta_Holm4)),digits=16)),
  paste("Max abs delta Holm196:",format(max(abs(result$delta_Holm196)),digits=16)),
  paste("Estados Holm4 discordantes:",sum(!result$coincide_estado4)),
  paste("Estados Holm196 discordantes:",sum(!result$coincide_estado196)),
  paste("Decisiones H4 Holm4 R:",sum(config$H4_signflip_Holm4_R)),
  paste("Decisiones H4 Holm196 R:",sum(config$H4_signflip_Holm196_R)),
  paste("Decisiones H4 Holm4 discordantes:",sum(!config$coincide_R_Python4)),
  paste("Decisiones H4 Holm196 discordantes:",sum(!config$coincide_R_Python196)),
  paste("Contrastes con rangos absolutos empatados:",sum(result$empates_rangos_abs)),
  paste("Contrastes cuyo conteo exacto depende de tolerancia:",sum(result$count2!=result$count_strict)),
  "ADVERTENCIAS: signflip requiere intercambiabilidad/simetria de signos bajo H0.",
  "La prueba Wilcoxon aproximada de R no reproduce necesariamente SciPy exact.",
  "Holm global controla FWER solo si los p individuales son validos.",
  "Sin margen sustantivo previo, no se puede concluir equivalencia de magnitudes.",
  "No se modifica H1-H6 ni H7_09-H7_14.")
writeLines(report,files[5],useBytes=TRUE)
cat(paste(report,collapse="\n"),"\n")
cat("\nSalidas en:",out,"\n")
