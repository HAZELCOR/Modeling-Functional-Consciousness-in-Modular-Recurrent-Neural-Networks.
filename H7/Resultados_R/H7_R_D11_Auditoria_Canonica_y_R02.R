# H7 | D11 - auditoria relacional canonica y verificacion de indicadores R02
# R base; no modifica fuentes ni salidas previas. Ejecutar con Source en RStudio.
options(stringsAsFactors=FALSE, scipen=999)
base <- file.path(path.expand('~'),'Downloads','Proyecto_IEEE_Final','04_Respaldos',
                  'Proyecto_IEEE','02_Data','H7')
py <- file.path(base,'Resultados_Python'); rr <- file.path(base,'Resultados_R')
if (!dir.exists(py) || !dir.exists(rr)) stop('No existen ambas carpetas de H7.')
source_names <- c(
 C01='H7_C01_matriz_3507_configuraciones.csv',
 A='H7_M16_A_malla_pesos_3507.csv',
 H3='H7_C05_H3_inferencia_3507.csv',
 H5='H7_C08_H5_robustez_3507.csv',
 S='H7_C10_H5_precedencia_individual_por_semilla.csv',
 P='H7_C11_H5_pruebas_Holm_3507.csv',
 G='H7_C14_agregaciones_matematicas_48020.csv',
 B='H7_M16_B_malla_agregaciones_49.csv',
 T='H7_C20_H1_H5_pruebas_agregaciones.csv',
 D='H7_C21_H1_H5_decisiones_49.csv',
 H4='H7_C25_H4_detalle_20_semillas_49.csv',
 Q='H7_C34_H4_3920_pares_auditoria.csv',
 R1='H7_R01_196_signflip_independiente.csv',
 R2='H7_R02_49_decisiones_independientes.csv',
 R3='H7_R03_diagnostico_discrepancias.csv',
 R4='H7_R04_robustez_descriptiva.csv')
paths <- ifelse(substr(names(source_names),1,1)=='R',
                file.path(rr,source_names),file.path(py,source_names))
if(any(!file.exists(paths)))stop('Faltan fuentes originales:\n',
  paste(paths[!file.exists(paths)],collapse='\n'))
out_names <- c('H7_R_D11_relaciones_canonicas.csv',
 'H7_R_D12_claves_no_emparejadas.csv',
 'H7_R_D13_comparacion_contenidos.csv',
 'H7_R_D14_auditoria_R02_indicadores.csv',
 'H7_R_D15_trazabilidad_y_dictamen.csv')
outputs <- file.path(rr,out_names)
if(any(file.exists(outputs)))stop('Proteccion contra sobrescritura: ',
 paste(basename(outputs[file.exists(outputs)]),collapse=', '))
read_text <- function(p){
 w <- character()
 x <- withCallingHandlers(read.csv(p,colClasses='character',check.names=FALSE,
   fileEncoding='UTF-8-BOM',na.strings=NULL,fill=FALSE,comment.char='',
   stringsAsFactors=FALSE),warning=function(z){w <<- c(w,conditionMessage(z));
   invokeRestart('muffleWarning')})
 if(length(w))stop('Advertencia de lectura en ',p,': ',paste(w,collapse='; '))
 if(anyDuplicated(names(x)))stop('Columnas duplicadas en ',p)
 x
}
dat <- lapply(paths,read_text);names(dat) <- names(source_names)
# Los seis niveles son parte del diseno documentado, no estimaciones de datos.
allowed_phi <- c(0.10,0.20,0.35,0.50,0.75,1.00)
phi_tol <- 1e-12
numeric_tol <- 1e-12
issues <- character()
canon_phi <- function(x,integ,tabla){
 x <- trimws(as.character(x)); integ <- trimws(as.character(integ))
 empty <- is.na(x)|x==''|toupper(x)=='NA'
 if(any(!(integ %in% c('ratio','normalized'))))
   stop(tabla,': integration desconocida')
 if(any(integ=='ratio' & !empty))stop(tabla,': ratio contiene phi0 no vacio')
 if(any(integ=='normalized' & empty))stop(tabla,': normalized contiene phi0 vacio')
 out <- rep('NO_APLICA',length(x));ix <- which(integ=='normalized')
 if(length(ix)){
  val <- suppressWarnings(as.numeric(x[ix]))
  if(any(!is.finite(val)))stop(tabla,': phi0 no numerico o no finito')
  delta <- abs(outer(val,allowed_phi,'-'))
  pos <- max.col(-delta,ties.method='first')
  if(any(delta[cbind(seq_along(ix),pos)]>phi_tol))
   stop(tabla,': phi0 fuera de los seis niveles y tolerancia ',phi_tol)
  out[ix] <- sprintf('%.2f',allowed_phi[pos])
 }
 out
}
# Claves con longitud prefijada para evitar colisiones por separadores.
makekey <- function(d,cols,tabla){
 if(!all(cols %in% names(d)))stop(tabla,': columnas ausentes: ',
   paste(setdiff(cols,names(d)),collapse=', '))
 z <- lapply(cols,function(v){
  x <- if(v=='phi0')canon_phi(d$phi0,d$integration,tabla) else trimws(as.character(d[[v]]))
  if(v!='phi0' && any(is.na(x)|x==''))stop(tabla,': clave vacia en ',v)
  paste0(nchar(x,type='bytes'),':',x)
 })
 do.call(paste,c(z,sep='|'))
}
config <- c('integration','phi0','weight_id')
agg <- c('integration','phi0','aggregation')
contrast <- c(agg,'measure','flank')
h4key <- c(contrast,'seed')
rels <- list(
 list('C01_vs_M16_A','C01','A',config,TRUE,TRUE),
 list('C01_vs_H3','C01','H3',config,TRUE,TRUE),
 list('C01_vs_H5','C01','H5',config,TRUE,TRUE),
 list('C01_vs_H5_semillas','C01','S',config,TRUE,FALSE),
 list('C01_vs_H5_Holm','C01','P',config,TRUE,FALSE),
 list('M16_B_vs_C21','B','D',agg,TRUE,TRUE),
 list('M16_B_vs_C20','B','T',agg,TRUE,FALSE),
 list('M16_B_vs_C14','B','G',agg,TRUE,FALSE),
 list('H4_C25_vs_C34','H4','Q',h4key,TRUE,TRUE),
 list('H4_C34_vs_R01','Q','R1',contrast,FALSE,TRUE),
 list('R01_vs_R03','R1','R3',contrast,TRUE,TRUE),
 list('M16_B_vs_R02','B','R2',agg,TRUE,TRUE))
rel_rows <- list(); missing_rows <- list()
for(r in rels){
 label<-r[[1]];ln<-r[[2]];rn<-r[[3]];cols<-r[[4]]
 lk<-makekey(dat[[ln]],cols,ln);rk<-makekey(dat[[rn]],cols,rn)
 lu<-unique(lk);ru<-unique(rk)
 leftonly<-setdiff(lu,ru);rightonly<-setdiff(ru,lu)
 dl<-sum(duplicated(lk));dr<-sum(duplicated(rk))
 ok<-!length(leftonly)&&!length(rightonly)&&(!r[[5]]||dl==0L)&&(!r[[6]]||dr==0L)
 rel_rows[[length(rel_rows)+1L]]<-data.frame(relacion=label,
  filas_izq=length(lk),filas_der=length(rk),claves_izq=length(lu),
  claves_der=length(ru),solo_izq=length(leftonly),solo_der=length(rightonly),
  duplicados_izq=dl,duplicados_der=dr,duplicados_izq_permitidos=!r[[5]],
  duplicados_der_permitidos=!r[[6]],estado=if(ok)'OK' else 'REVISAR')
 for(side in c('izquierda','derecha')){
  kk<-if(side=='izquierda')leftonly else rightonly
  if(length(kk))missing_rows[[length(missing_rows)+1L]]<-data.frame(
   relacion=label,lado=side,clave_canonica=kk,stringsAsFactors=FALSE)
 }
}
relations <- do.call(rbind,rel_rows)
missing <- if(length(missing_rows))do.call(rbind,missing_rows) else
 data.frame(relacion=character(),lado=character(),clave_canonica=character())
comparisons <- list()
addcmp <- function(label,field,n,maximum,estado,detalle=''){
 comparisons[[length(comparisons)+1L]] <<- data.frame(
  comparacion=label,campo=field,n_comparados=as.integer(n),
  diferencia_maxima=as.numeric(maximum),estado=estado,detalle=detalle)
}
# Alineacion completa y unica para comparaciones 1:1.
align <- function(left,right,cols,ln,rn){
 kl<-makekey(left,cols,ln);kr<-makekey(right,cols,rn)
 if(anyDuplicated(kl)||anyDuplicated(kr)||length(kl)!=length(kr)||
    !setequal(kl,kr))return(NULL)
 match(kl,kr)
}
compare_num <- function(label,l,r,cols,fields,ln,rn){
 idx<-align(l,r,cols,ln,rn)
 for(v in fields){
  if(is.null(idx)){addcmp(label,v,0,NA_real_,'NO_EJECUTADO','Claves no emparejadas');next}
  if(!(v %in% names(l)&&v %in% names(r))){
   addcmp(label,v,0,NA_real_,'NO_EJECUTADO','Columna ausente');next}
  a<-suppressWarnings(as.numeric(l[[v]]));b<-suppressWarnings(as.numeric(r[[v]][idx]))
  if(any(!is.finite(a)|!is.finite(b))){
   addcmp(label,v,length(a),NA_real_,'REVISAR','Numero no finito');next}
  dd<-abs(a-b);maximum<-max(dd)
  addcmp(label,v,length(a),maximum,if(all(dd<=numeric_tol))'OK' else 'REVISAR',
   paste0('Tolerancia absoluta ',format(numeric_tol,scientific=TRUE)))
 }
}
compare_text <- function(label,l,r,cols,fields,ln,rn){
 idx<-align(l,r,cols,ln,rn)
 for(v in fields){
  if(is.null(idx)){addcmp(label,v,0,NA_real_,'NO_EJECUTADO','Claves no emparejadas');next}
  if(!(v %in% names(l)&&v %in% names(r))){
   addcmp(label,v,0,NA_real_,'NO_EJECUTADO','Columna ausente');next}
  a<-tolower(trimws(as.character(l[[v]])))
  b<-tolower(trimws(as.character(r[[v]][idx])))
  mismatch<-sum(is.na(a)!=is.na(b)|(!is.na(a)&!is.na(b)&a!=b))
  addcmp(label,v,length(a),mismatch,if(mismatch==0)'OK' else 'REVISAR',
    'diferencia_maxima representa numero de valores distintos')
 }
}
compare_num('C01_vs_M16_A',dat$C01,dat$A,config,paste0('lambda',1:5),'C01','A')
compare_num('C25_vs_C34',dat$H4,dat$Q,h4key,
 c('central','flank_mean','central_minus_flank'),'H4','Q')
compare_num('M16_B_vs_C21',dat$B,dat$D,agg,
 c('H5_primera_poda_C','H5_primera_poda_accuracy','H3_rho_kappa',
   'H3_rho_L','H3_p_Holm_kappa','H3_p_Holm_L'),'B','D')
compare_text('M16_B_vs_C21',dat$B,dat$D,agg,
 c('H1','H2','H3_kappa','H3_L_positiva_significativa','H4',
   'H5_precedencia_grupal','cinco_criterios'),'B','D')
# Verificacion independiente de la identidad aritmetica en cada fuente H4.
for(nm in c('H4','Q')){
 d<-dat[[nm]]
 vals<-lapply(d[c('central','flank_mean','central_minus_flank')],function(x)
  suppressWarnings(as.numeric(x)))
 if(any(!is.finite(unlist(vals)))){
  addcmp(paste0(nm,'_identidad'),'central_minus_flank',nrow(d),NA_real_,
   'REVISAR','No finitos')
 } else {
  dd<-abs(vals[[1]]-vals[[2]]-vals[[3]])
  addcmp(paste0(nm,'_identidad'),'central_minus_flank',nrow(d),max(dd),
   if(all(dd<=numeric_tol))'OK' else 'REVISAR','central - flank_mean - diferencia')
 }
}
content <- do.call(rbind,comparisons)
# R02: no alterar las decisiones; recalcular solamente indicadores de concordancia.
R2 <- dat$R2
bool <- function(x,field){
 z<-toupper(trimws(as.character(x)))
 if(any(!(z %in% c('TRUE','FALSE'))))stop('R02: booleano invalido en ',field)
 z=='TRUE'
}
fields <- c('H4_signflip_Holm4_R','H4_signflip_Holm4_Python',
 'H4_signflip_Holm196_R','H4_signflip_Holm196_Python',
 'coincide_R_Python4','coincide_R_Python196')
if(!all(fields %in% names(R2)))stop('R02 carece de columnas requeridas')
calc4 <- bool(R2[[fields[1]]],fields[1])==bool(R2[[fields[2]]],fields[2])
calc196 <- bool(R2[[fields[3]]],fields[3])==bool(R2[[fields[4]]],fields[4])
old4 <- bool(R2[[fields[5]]],fields[5]);old196<-bool(R2[[fields[6]]],fields[6])
R2audit <- data.frame(integration=R2$integration,phi0_original=R2$phi0,
 phi0_canonico=canon_phi(R2$phi0,R2$integration,'R02'),
 aggregation=R2$aggregation,
 R_Holm4=bool(R2[[fields[1]]],fields[1]),
 Python_Holm4=bool(R2[[fields[2]]],fields[2]),
 coincide4_registrado=old4,coincide4_recalculado=calc4,
 indicador4_inconsistente=old4!=calc4,
 R_Holm196=bool(R2[[fields[3]]],fields[3]),
 Python_Holm196=bool(R2[[fields[4]]],fields[4]),
 coincide196_registrado=old196,coincide196_recalculado=calc196,
 indicador196_inconsistente=old196!=calc196)
# Concordancia de decisiones almacenadas entre R02 y M16_B, sin sustituir inferencia.
idx<-align(dat$B,R2,agg,'B','R2')
if(is.null(idx)){
 addcmp('M16_B_vs_R02','decisiones_H4',0,NA_real_,'NO_EJECUTADO','Claves no emparejadas')
} else {
 for(v in c('H4_signflip_Holm4_R','H4_signflip_Holm196_R',
             'H4_signflip_Holm4_Python','H4_signflip_Holm196_Python')){
  if(!(v %in% names(dat$B)))next
  a<-bool(dat$B[[v]],paste0('B:',v));b<-bool(R2[[v]][idx],paste0('R02:',v))
  addcmp('M16_B_vs_R02',v,length(a),sum(a!=b),
         if(all(a==b))'OK' else 'REVISAR','diferencia_maxima = discrepancias booleanas')
 }
}
content<-do.call(rbind,comparisons)
# Trazabilidad de los archivos efectivamente usados; sha256 por shasum de macOS.
sha256 <- function(p){
 sh <- Sys.which('shasum')
 if(!nzchar(sh))return(NA_character_)
 z<-suppressWarnings(system2(sh,c('-a','256',shQuote(p)),stdout=TRUE,stderr=FALSE))
 if(!length(z)||!grepl('^[a-fA-F0-9]{64} ',z[1]))return(NA_character_)
 sub(' .*','',z[1])
}
trace <- data.frame(tipo='FUENTE',elemento=names(source_names),
 detalle=unname(source_names),valor=vapply(paths,sha256,character(1)))
summary <- data.frame(tipo='CONTROL',
 elemento=c('estado','n_relaciones','relaciones_revisar','claves_exclusivas',
 'comparaciones_revisar','comparaciones_no_ejecutadas',
 'R02_indicadores4_inconsistentes','R02_indicadores196_inconsistentes',
 'phi0_tolerancia','comparacion_numerica_tolerancia',
 'Rscript_version','fecha_ejecucion','alcance'),
 detalle='',valor=c(
 if(all(relations$estado=='OK')&&all(content$estado=='OK')&&
    !any(R2audit$indicador4_inconsistente|R2audit$indicador196_inconsistente))
    'CONTROLES_SIN_DISCREPANCIAS' else 'REVISAR_HALLAZGOS',
 nrow(relations),sum(relations$estado!='OK'),nrow(missing),
 sum(content$estado=='REVISAR'),sum(content$estado=='NO_EJECUTADO'),
 sum(R2audit$indicador4_inconsistente),sum(R2audit$indicador196_inconsistente),
 format(phi_tol,scientific=TRUE),format(numeric_tol,scientific=TRUE),
 R.version.string,format(Sys.time(),'%Y-%m-%d %H:%M:%S %z'),
 'Auditoria relacional y de indicadores; no recalcula p-valores ni certifica H1-H5'))
trace <- rbind(trace,summary)
# Publicacion sin sobrescribir: verificar antes de cada escritura.
objects<-list(relations,missing,content,R2audit,trace)
tmp<-paste0(outputs,'.parcial_',Sys.getpid())
on.exit_cleanup <- function(){for(f in tmp)if(file.exists(f))unlink(f)}
tryCatch({
 for(i in seq_along(tmp))write.csv(objects[[i]],tmp[i],row.names=FALSE,na='')
 if(any(file.exists(outputs)))stop('Se detectaron salidas existentes durante la ejecucion')
 for(i in seq_along(outputs)){
  if(!file.rename(tmp[i],outputs[i]))stop('No se pudo publicar ',outputs[i])
 }
},error=function(e){on.exit_cleanup();stop(e)})
cat('\nH7 D11 FINALIZADO\n')
cat('Relaciones:',nrow(relations),' | requieren revision:',sum(relations$estado!='OK'),'\n')
cat('Comparaciones de contenido:',nrow(content),' | requieren revision:',
 sum(content$estado=='REVISAR'),'\n')
cat('Indicadores R02 inconsistentes Holm4:',sum(R2audit$indicador4_inconsistente),
 ' | Holm196:',sum(R2audit$indicador196_inconsistente),'\n')
cat('Salidas:\n',paste(outputs,collapse='\n'),'\n')
