# H9: análisis reproducible, sin modificar CSV de origen. Base R únicamente.
# Uso: Rscript H9_analisis_inferencial.R /ruta/H9_Reproduccion_ID /ruta/Resultados_R/nueva_carpeta
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=2L) stop('Uso: Rscript H9_analisis_inferencial.R CARPETA_FULL CARPETA_SALIDA_NUEVA')
input <- normalizePath(args[1], mustWork=TRUE)
output <- args[2]
if (file.exists(output)) stop('La carpeta de salida ya existe; no sobrescribir')
meta_path <- file.path(input,'run_metadata.json')
if (!file.exists(meta_path)) stop('Falta run_metadata.json')
# Verificación preliminar independiente en Python antes de este análisis.
# No se interpreta el JSON con paquetes opcionales: comprobar estado mediante verificador Python.
main <- read.csv(file.path(input,'experiment_results.csv'),check.names=FALSE,stringsAsFactors=FALSE)
amp <- read.csv(file.path(input,'amplitude_results.csv'),check.names=FALSE,stringsAsFactors=FALSE)
conditions <- c('baseline','gi_1.5','gi_2','gi_3','gi_4','ge_0.8_gi_2','ge_0.6_gi_3','coupling_0.7','coupling_0.5','coupling_0.3')
seeds <- 100:119
expected <- expand.grid(seed=seeds,condition=conditions,stringsAsFactors=FALSE)
key <- function(x) paste(x$seed,x$condition,sep='|')
if (nrow(main)!=200L || anyDuplicated(key(main)) || !setequal(key(main),key(expected))) stop('200 claves principales inválidas')
if (nrow(amp)!=2000L || anyDuplicated(paste(amp$seed,amp$condition,sprintf('%.12f',amp$amplitude),sep='|'))) stop('2000 claves de amplitud inválidas')
if (!all(c('C','pci','c1','c2','c3','c4','c5','accuracy','ignition') %in% names(main))) stop('Columnas incompletas')
for (v in c('C','pci','c1','c2','c3','c4','c5','accuracy','ignition')) if (any(!is.finite(main[[v]]))) stop('No finito en ',v)
if (any(abs(main$C-rowMeans(main[,paste0('c',1:5)]))>1e-10)) stop('C no coincide con componentes')
if (any(!is.finite(amp$accuracy)) || any(!is.finite(amp$ignition))) stop('Amplitudes no finitas')
for (i in seq_len(nrow(main))) {
  x <- amp[amp$seed==main$seed[i] & amp$condition==main$condition[i],]
  x <- x[order(x$amplitude),]
  if (nrow(x)!=10L || any(abs(x$amplitude-seq(0,1,length.out=10))>1e-12)) stop('Amplitudes incorrectas')
  if (abs(main$accuracy[i]-mean(tail(x$accuracy,3)))>1e-12 || abs(main$ignition[i]-mean(x$ignition))>1e-12) stop('Agregación incorrecta')
}
# Exacto por enumeración combinatoria dinámica de rangos duplicados, incluso con empates.
# Diferencias exactamente cero se excluyen. Estadístico T+ = suma de rangos positivos.
# Bajo H0 de simetría, signos equiprobables; p bilateral = min(1,2*min(P(T<=t),P(T>=t))).
exact_wilcox <- function(d) {
  if (any(!is.finite(d))) stop('Diferencias no finitas')
  nz <- d[d!=0]
  if (!length(nz)) return(list(p=1,T=0,n=0,method='degenerate_all_zero'))
  ranks <- rank(abs(nz),ties.method='average')
  twice <- as.integer(round(2*ranks))
  if (any(abs(2*ranks-twice)>1e-10)) stop('Rangos incompatibles con enteros dobles')
  counts <- c(1)
  for (r in twice) {
    nextcounts <- numeric(length(counts)+r)
    nextcounts[seq_along(counts)] <- nextcounts[seq_along(counts)]+counts
    ix <- seq_along(counts)+r
    nextcounts[ix] <- nextcounts[ix]+counts
    counts <- nextcounts
  }
  t <- sum(twice[nz>0]); total <- sum(counts)
  p <- min(1,2*min(sum(counts[seq_len(t+1)])/total,sum(counts[(t+1):length(counts)])/total))
  list(p=p,T=t/2,n=length(nz),method='exact_sign_enumeration')
}
rows <- list(); j <- 0L
for (metric in c('C','pci')) {
  baseline <- main[main$condition=='baseline',c('seed',metric)]
  baseline <- baseline[match(seeds,baseline$seed),metric]
  for (cond in conditions[-1]) {
    y <- main[main$condition==cond,c('seed',metric)]
    y <- y[match(seeds,y$seed),metric]
    d <- y-baseline
    test <- exact_wilcox(d)
    j <- j+1L
    rows[[j]] <- data.frame(metric=metric,condition=cond,n_pairs=length(d),n_nonzero=test$n,
      n_negative=sum(d<0),n_positive=sum(d>0),n_zero=sum(d==0),
      mean_delta=mean(d),median_delta=median(d),sd_delta=sd(d),
      wilcox_T_plus=test$T,p_raw=test$p,method=test$method,stringsAsFactors=FALSE)
  }
}
res <- do.call(rbind,rows)
if (nrow(res)!=18L || any(!is.finite(res$p_raw))) stop('18 contrastes inválidos')
res$p_holm_18 <- p.adjust(res$p_raw,method='holm')
res$p_holm_9_sensitivity <- ave(res$p_raw,res$metric,FUN=function(p) p.adjust(p,method='holm'))
res$direction_negative <- res$mean_delta < 0
res$metric_supported <- res$direction_negative & res$p_holm_18 < .05
joint <- data.frame(condition=conditions[-1],C_supported=FALSE,PCI_supported=FALSE,joint_supported=FALSE)
for (i in seq_len(nrow(joint))) {
  cond <- joint$condition[i]
  joint$C_supported[i] <- res$metric_supported[res$metric=='C' & res$condition==cond]
  joint$PCI_supported[i] <- res$metric_supported[res$metric=='pci' & res$condition==cond]
  joint$joint_supported[i] <- joint$C_supported[i] && joint$PCI_supported[i]
}
# Verificar la implementación frente a stats::wilcox.test en ejemplos sin empates.
for (z in list(c(-1,2,-3,4,-5),c(1,2,3,4,5),c(-1,-2,3,4,5,6))) {
  p1 <- exact_wilcox(z)$p
  p2 <- suppressWarnings(wilcox.test(z,mu=0,alternative='two.sided',exact=TRUE,correct=FALSE)$p.value)
  if (abs(p1-p2)>1e-12) stop('Prueba de concordancia Wilcoxon fallida')
}
dir.create(output,recursive=TRUE,showWarnings=FALSE)
if (!dir.exists(output)) stop('No se pudo crear carpeta nueva de salida')
write.csv(res,file.path(output,'H9_18_contrastes.csv'),row.names=FALSE,na='')
write.csv(joint,file.path(output,'H9_decision_conjunta.csv'),row.names=FALSE)
writeLines(c('REPRODUCCIÓN COMPUTACIONAL H9; no son datos históricos.',
 'Unidad estadística: 20 semillas 100-119; diferencias condición menos basal.',
 'Wilcoxon bilateral exacto mediante enumeración dinámica de signos, rangos promedio y ceros excluidos.',
 'Holm familia conjunta 18; Holm por métrica 9 solo sensibilidad.',
 'Regla: dos p ajustados <0.05 y ambas medias pareadas negativas.',
 paste('R:',R.version.string),paste('Entrada:',input)),file.path(output,'METODOLOGIA.txt'))
cat('Análisis H9 completo:',output,'\n')
