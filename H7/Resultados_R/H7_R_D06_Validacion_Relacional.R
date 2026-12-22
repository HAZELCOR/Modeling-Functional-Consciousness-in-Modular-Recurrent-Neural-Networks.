# H7 | D06: validacion relacional independiente de fuentes Python y R
# R base. Solo auditoria: no inferencia, descriptivos cientificos ni figuras.
# No modifica entradas ni sobrescribe salidas. Mac: ejecutar mediante Source.
options(stringsAsFactors=FALSE, scipen=999)
base <- file.path(path.expand('~'),'Downloads','Proyecto_IEEE_Final',
                  '04_Respaldos','Proyecto_IEEE','02_Data','H7')
py <- file.path(base,'Resultados_Python'); rr <- file.path(base,'Resultados_R')
stopifnot(dir.exists(py),dir.exists(rr))
outputs <- file.path(rr,c('H7_R_D06_relaciones.csv',
 'H7_R_D07_claves_compuestas.csv','H7_R_D08_phi0_por_integracion.csv',
 'H7_R_D09_discrepancias_relacionales.csv','H7_R_D10_dictamen_relacional.csv'))
if(any(file.exists(outputs))) stop('No se sobrescriben archivos: ',
 paste(basename(outputs[file.exists(outputs)]),collapse=', '))
req_py <- c('H7_C01_matriz_3507_configuraciones.csv',
 'H7_M16_A_malla_pesos_3507.csv','H7_C05_H3_inferencia_3507.csv',
 'H7_C08_H5_robustez_3507.csv','H7_C10_H5_precedencia_individual_por_semilla.csv',
 'H7_C11_H5_pruebas_Holm_3507.csv',
 'H7_C14_agregaciones_matematicas_48020.csv',
 'H7_M16_B_malla_agregaciones_49.csv',
 'H7_C20_H1_H5_pruebas_agregaciones.csv',
 'H7_C21_H1_H5_decisiones_49.csv',
 'H7_C25_H4_detalle_20_semillas_49.csv',
 'H7_C34_H4_3920_pares_auditoria.csv')
req_r <- c('H7_R01_196_signflip_independiente.csv',
 'H7_R02_49_decisiones_independientes.csv',
 'H7_R03_diagnostico_discrepancias.csv',
 'H7_R04_robustez_descriptiva.csv')
allpaths <- c(file.path(py,req_py),file.path(rr,req_r))
if(any(!file.exists(allpaths))) stop('Faltan entradas:\n',
 paste(allpaths[!file.exists(allpaths)],collapse='\n'))
read0 <- function(path) {
 warn <- character()
 d <- withCallingHandlers(utils::read.csv(path,check.names=FALSE,
  colClasses='character',na.strings=NULL,fileEncoding='UTF-8-BOM',
  stringsAsFactors=FALSE,fill=FALSE,comment.char='',quote='"'),
  warning=function(w){warn <<- c(warn,conditionMessage(w)); invokeRestart('muffleWarning')})
 if(length(warn)) stop('Advertencia de lectura en ',basename(path),': ',paste(warn,collapse=' | '))
 if(anyDuplicated(names(d))) stop('Encabezados duplicados: ',basename(path))
 d
}
dat <- lapply(allpaths,read0); names(dat) <- c(req_py,req_r)
get <- function(prefix) {i<-grep(paste0('^',prefix),names(dat)); if(length(i)!=1L)stop('Prefijo ambiguo: ',prefix);dat[[i]]}
C01<-get('H7_C01_'); A<-get('H7_M16_A_'); H3<-get('H7_C05_')
H5<-get('H7_C08_'); S<-get('H7_C10_'); P<-get('H7_C11_')
G<-get('H7_C14_'); B<-get('H7_M16_B_'); T<-get('H7_C20_')
D<-get('H7_C21_'); H4<-get('H7_C25_'); Q<-get('H7_C34_')
R1<-get('H7_R01_');R2<-get('H7_R02_');R3<-get('H7_R03_');R4<-get('H7_R04_')
relations<-list(); keys<-list(); phi<-list(); discrep<-list()
add <- function(target,df) { target[[length(target)+1L]] <- df; target }
issue <- function(tabla,prueba,tipo,detalle,n=NA_integer_) {
 discrep[[length(discrep)+1L]] <<- data.frame(tabla=tabla,prueba=prueba,
  severidad=tipo,detalle=as.character(detalle),n_afectados=as.integer(n))
}
# Normalizacion exclusiva para cotejo de claves: NO modifica el contenido.
canon <- function(x) {x<-trimws(as.character(x)); x[is.na(x)|x==''] <- '<NA>'; x}
# phi0 puede ser NA legitimo: no sustituir por 0.
makekey <- function(d,cols) {
 missing<-setdiff(cols,names(d));if(length(missing))stop('Faltan columnas: ',paste(missing,collapse=','))
 if(!nrow(d))return(character())
 do.call(paste,c(lapply(d[cols],function(v) {
  v<-canon(v); paste0(nchar(v,type='bytes'),':',v)
 }),sep='|'))
}
keytest <- function(label,d,cols,expected=NA_integer_,require_unique=TRUE) {
 k<-makekey(d,cols); du<-sum(duplicated(k));u<-length(unique(k))
 keys[[length(keys)+1L]] <<- data.frame(tabla=label,columnas=paste(cols,collapse=' + '),
 filas=nrow(d),claves_unicas=u,duplicados=du,esperado=expected,
 resultado=if((!require_unique||du==0L)&&(is.na(expected)||u==expected))'OK' else 'REVISAR')
 if(require_unique && du>0)issue(label,'UNICIDAD','ERROR',paste('Clave repetida:',paste(cols,collapse='+')),du)
 if(!is.na(expected)&&u!=expected)issue(label,'CARDINALIDAD','ERROR',paste('Esperado',expected,'obtenido',u),abs(u-expected))
 invisible(k)
}
compare <- function(label,left,right,colsL,colsR=colsL,uniqueL=TRUE,uniqueR=TRUE) {
 kl<-makekey(left,colsL);kr<-makekey(right,colsR)
 dl<-sum(duplicated(kl));dr<-sum(duplicated(kr))
 ul<-unique(kl);ur<-unique(kr)
 missL<-sum(!(ul %in% ur));missR<-sum(!(ur %in% ul))
 status<-if(!missL&&!missR&&(!uniqueL||!dl)&&(!uniqueR||!dr))'OK' else 'REVISAR'
 relations[[length(relations)+1L]] <<- data.frame(relacion=label,
 columnas_izq=paste(colsL,collapse='+'),columnas_der=paste(colsR,collapse='+'),
 filas_izq=length(kl),filas_der=length(kr),claves_izq=length(ul),
 claves_der=length(ur),duplicadas_izq=dl,duplicadas_der=dr,
 solo_izq=missL,solo_der=missR,estado=status)
 if(status!='OK')issue(label,'COBERTURA_CLAVES','ERROR',paste('Solo izquierda:',missL,
 '; solo derecha:',missR,'; duplicados:',dl,'/',dr),missL+missR+dl+dr)
 invisible(list(kl=kl,kr=kr))
}
config <- c('integration','phi0','weight_id')
for(n in c('H7_C01','H7_M16_A','H7_C05','H7_C08','H7_C10','H7_C11')){
 d<-switch(n,H7_C01=C01,H7_M16_A=A,H7_C05=H3,H7_C08=H5,H7_C10=S,H7_C11=P)
 keytest(n,d,config,3507L,require_unique=n %in% c('H7_C01','H7_M16_A','H7_C05','H7_C08'))
}
keytest('M16_A_id',A,'id_configuracion',3507L)
for(pair in list(list('C01_vs_M16_A',C01,A),list('C01_vs_H3',C01,H3),
 list('C01_vs_H5',C01,H5),list('C01_vs_H5_semillas',C01,S),
 list('C01_vs_H5_Holm',C01,P)))compare(pair[[1]],pair[[2]],pair[[3]],config,
 uniqueL=TRUE,uniqueR=pair[[1]] %in% c('C01_vs_M16_A','C01_vs_H3','C01_vs_H5'))
# Comparacion de pesos numericos tras union por clave, con tolerancia fija.
ka<-makekey(A,config); kc<-makekey(C01,config); m<-match(kc,ka)
if(all(!is.na(m))&& !anyDuplicated(ka)&&!anyDuplicated(kc)){
 for(v in paste0('lambda',1:5)) {
  x<-suppressWarnings(as.numeric(C01[[v]]));y<-suppressWarnings(as.numeric(A[[v]][m]))
  bad<-which(is.na(x)!=is.na(y) | (!is.na(x)&!is.na(y)&abs(x-y)>1e-12))
  if(length(bad))issue('C01_vs_M16_A',paste0('PESO_',v),'ERROR',
   paste('Diferencias numéricas, primeras filas C01:',paste(head(bad,8),collapse=',')),length(bad))
 }
}
# Contrastar columnas compartidas cuyo significado es claramente equivalente.
shared <- list(c('H5_primera_poda_C','H5_primera_poda_C_Holm'),
 c('H5_primera_poda_exactitud','H5_primera_poda_accuracy_Holm'))
# NO comparar automaticamente estas columnas: una es descriptiva y la otra inferencial.
# Para H5 comprobar agrupacion por semilla y particion exhaustiva de estados.
ks<-makekey(S,c(config,'seed'));keytest('H5_semillas',S,c(config,'seed'),70140L)
counts<-table(makekey(S,config));bad<-which(counts!=20L)
if(length(bad))issue('H5_semillas','20_POR_CONFIG','ERROR','Configuraciones con n != 20',length(bad))
kp<-makekey(P,c(config,'medida','poda'))
keytest('H5_Holm_contrastes',P,c(config,'medida','poda'),42084L)
countsP<-table(makekey(P,config));badP<-which(countsP!=12L)
if(length(badP))issue('H5_Holm','12_POR_CONFIG','ERROR','Configuraciones con n != 12',length(badP))
# H5: cotejo de sumas por semilla con el resumen C08, si son enteros validos.
if(all(c('H5_semillas_C_antes_accuracy','H5_semillas_C_igual_accuracy',
 'H5_semillas_C_despues_accuracy','H5_semillas_sin_ambos_descensos') %in% names(H5))){
 for(v in c('H5_semillas_C_antes_accuracy','H5_semillas_C_igual_accuracy',
 'H5_semillas_C_despues_accuracy','H5_semillas_sin_ambos_descensos')){
  x<-suppressWarnings(as.numeric(H5[[v]]))
  if(any(!is.finite(x)))issue('H5_resumen','CONTEO_NO_NUMERICO','ERROR',v,sum(!is.finite(x)))
 }
 xx<-suppressWarnings(rowSums(sapply(H5[c('H5_semillas_C_antes_accuracy',
 'H5_semillas_C_igual_accuracy','H5_semillas_C_despues_accuracy',
 'H5_semillas_sin_ambos_descensos')],as.numeric)))
 if(any(xx!=20,na.rm=TRUE))issue('H5_resumen','PARTICION_20','ERROR',
  'Suma de estados de semilla diferente de 20',sum(xx!=20,na.rm=TRUE))
}
# Agregaciones: claves de configuracion y registros originales.
agg <- c('integration','phi0','aggregation')
keytest('M16_B',B,agg,49L);keytest('C21',D,agg,49L)
compare('M16_B_vs_C21',B,D,agg)
compare('M16_B_vs_C20',B,T,agg,uniqueR=FALSE)
compare('M16_B_vs_C14',B,G,agg,uniqueR=FALSE)
for(obj in list(list('C20',T,25L),list('C14',G,NA_integer_))){
 n<-obj[[1]];d<-obj[[2]];target<-obj[[3]]
 cnt<-table(makekey(d,agg))
 if(!is.na(target)&&any(cnt!=target))issue(n,'REGISTROS_POR_CONFIG','ERROR',
  paste('Se esperaban',target,'filas por configuración'),sum(cnt!=target))
}
# H4: clave compuesta y preservacion de pares por semilla.
h4key<-c(agg,'measure','flank','seed')
keytest('H4_C25',H4,h4key,3920L);keytest('H4_C34',Q,h4key,3920L)
compare('H4_C25_vs_C34',H4,Q,h4key)
for(obj in list(list('C25',H4),list('C34',Q))){
 d<-obj[[2]];ct<-table(makekey(d,c(agg,'measure','flank')))
 if(length(ct)!=196L)issue(obj[[1]],'196_CONTRASTES','ERROR',
  paste('Encontrados',length(ct),'contrastes'),abs(length(ct)-196L))
 if(any(ct!=20L))issue(obj[[1]],'20_SEMILLAS_POR_CONTRASTE','ERROR',
  'Hay contrastes con n diferente de 20',sum(ct!=20L))
}
# Coincidencia numerica de observaciones originales C25 y C34.
k25<-makekey(H4,h4key);k34<-makekey(Q,h4key); mm<-match(k25,k34)
if(all(!is.na(mm))&&!anyDuplicated(k34)){
 for(v in c('central','flank_mean','central_minus_flank')){
  a<-suppressWarnings(as.numeric(H4[[v]]));b<-suppressWarnings(as.numeric(Q[[v]][mm]))
  bad<-which(xor(is.na(a),is.na(b))|(!is.na(a)&!is.na(b)&abs(a-b)>1e-12))
  if(length(bad))issue('H4_C25_vs_C34',paste0('VALOR_',v),'ERROR',
    paste('Diferencias; primeras filas:',paste(head(bad,8),collapse=',')),length(bad))
 }
}
# Resultados R: cobertura de contrastes y configuraciones.
keytest('R01',R1,c(agg,'measure','flank'),196L)
keytest('R03',R3,c(agg,'measure','flank'),196L)
keytest('R02',R2,agg,49L)
compare('H4_C34_vs_R01',Q,R1,c(agg,'measure','flank'),uniqueL=FALSE)
compare('R01_vs_R03',R1,R3,c(agg,'measure','flank'))
compare('M16_B_vs_R02',B,R2,agg)
# R04 tiene nivel agregado (aggregation x measure x flank); no unir por configuracion.
keytest('R04_resumen',R4,c('aggregation','measure','flank'),28L)
# phi0: clasificacion observacional por integracion (sin asignar significado causal).
for(n in c('C01','M16_A','H3','H5','H5_semillas','H5_Holm','C14','M16_B','C20','C21','H4_C25','H4_C34','R01','R02','R03')){
 d<-switch(n,C01=C01,M16_A=A,H3=H3,H5=H5,H5_semillas=S,H5_Holm=P,
 C14=G,M16_B=B,C20=T,C21=D,H4_C25=H4,H4_C34=Q,R01=R1,R02=R2,R03=R3)
 for(integ in unique(canon(d$integration))){
  idx<-which(canon(d$integration)==integ);v<-canon(d$phi0[idx]);na<-sum(v=='<NA>')
  phi[[length(phi)+1L]]<-data.frame(tabla=n,integration=integ,filas=length(idx),
   phi0_vacio=na,phi0_presente=length(idx)-na,
   valores_phi0_presentes=paste(sort(unique(v[v!='<NA>'])),collapse=' | '),
   estado=if(na==0)'SOLO_PRESENTE' else if(na==length(idx))'SOLO_VACIO' else 'MIXTO_REVISAR')
 }
}
# Verificacion de diseño: peso no debe variar dentro de su weight_id.
for(v in paste0('lambda',1:5)){
 z<-split(canon(C01[[v]]),canon(C01$weight_id))
 bad<-sum(vapply(z,function(a)length(unique(a))!=1L,logical(1)))
 if(bad)issue('C01','PESO_INCONSISTENTE','ERROR',paste(v,'varia para un weight_id'),bad)
}
# Tablas auditables, aun si no hay discrepancias.
bind <- function(x,template)if(length(x))do.call(rbind,x) else template[FALSE,,drop=FALSE]
rel <- bind(relations,data.frame(relacion='',columnas_izq='',columnas_der='',filas_izq=0,
 filas_der=0,claves_izq=0,claves_der=0,duplicadas_izq=0,duplicadas_der=0,solo_izq=0,solo_der=0,estado=''))
ky <- bind(keys,data.frame(tabla='',columnas='',filas=0,claves_unicas=0,duplicados=0,esperado=0,resultado=''))
ph <- bind(phi,data.frame(tabla='',integration='',filas=0,phi0_vacio=0,phi0_presente=0,
 valores_phi0_presentes='',estado=''))
di <- bind(discrep,data.frame(tabla='',prueba='',severidad='',detalle='',n_afectados=0L))
# Dictamen: NO declarar aprobado si existen errores, o si hay phi0 MIXTO.
status <- if(nrow(di))'REVISAR_DISCREPANCIAS' else if(any(ph$estado=='MIXTO_REVISAR'))
 'REVISAR_PHI0' else 'CONTROLES_RELACIONALES_SIN_INCIDENTES'
dict <- data.frame(indicador=c('estado','archivos_entrada','relaciones','relaciones_revisar',
 'claves_evaluadas','claves_revisar','grupos_phi0','grupos_phi0_mixtos','discrepancias',
 'alcance'),valor=c(status,length(dat),nrow(rel),sum(rel$estado!='OK'),nrow(ky),
 sum(ky$resultado!='OK'),nrow(ph),sum(ph$estado=='MIXTO_REVISAR'),nrow(di),
 'Auditoria estructural y relacional; NO valida hipotesis ni sustituye inferencia')))
# Escritura provisional, luego renombrado: evita salidas parciales en error de lectura.
tmp <- paste0(outputs,'.parcial_',Sys.getpid())
for(i in seq_along(outputs))utils::write.csv(list(rel,ky,ph,di,dict)[[i]],tmp[i],
 row.names=FALSE,na='')
for(i in seq_along(outputs)){
 if(file.exists(outputs[i]))stop('Destino aparecio durante ejecucion: ',outputs[i])
 if(!file.rename(tmp[i],outputs[i]))stop('No se pudo publicar: ',outputs[i])
}
cat('\nD06 terminado. Dictamen:',status,'\n')
cat('Relaciones:',nrow(rel),' | discrepancias:',nrow(di),' | grupos phi0:',nrow(ph),'\n')
cat('Salidas:\n',paste(outputs,collapse='\n'),'\n')
