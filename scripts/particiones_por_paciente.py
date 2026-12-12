"""Genera particiones de validacion cruzada agrupadas por paciente (2, 5 y 10),
estratificadas por clase, con semilla 1. Ejecutar desde la raiz del repositorio
despues de descomprimir caracteristicas/AlexNet_fc7_ImageNet.zip.
Cada k{k}/tr{f}.arff y k{k}/te{f}.arff se evalua en WEKA con -t y -T."""
import csv, random, collections, os
arch=list(csv.DictReader(open('caracteristicas/AlexNet_fc7_ImageNet_archivos.csv')))
grp={r['archivo']:r['paciente_estimado'] for r in csv.DictReader(open('grupos_pacientes_estimados.csv'))}
pid=[]
for r in arch:
    c='1' if r['Clase']=='Anormal' else '2'
    pid.append(grp[f"{c}/{r['Archivo']}"])
lines=open('caracteristicas/AlexNet_fc7_ImageNet.arff').read().split('\n')
di=[i for i,l in enumerate(lines) if l.strip().lower()=='@data'][0]
header='\n'.join(lines[:di+1]); data=[l for l in lines[di+1:] if l.strip()]
assert len(data)==len(pid)==1027
for i,l in enumerate(data):
    assert l.rsplit(',',1)[1]==arch[i]['Clase'], i
pats=sorted(set(pid)); A=[p for p in pats if p[0]=='A']; N=[p for p in pats if p[0]=='N']
for k in (2,5,10):
    rnd=random.Random(1); a=A[:]; n=N[:]; rnd.shuffle(a); rnd.shuffle(n)
    fold={}
    for j,p in enumerate(a): fold[p]=j%k
    for j,p in enumerate(n): fold[p]=(j+len(a))%k   # continue round-robin for balance
    os.makedirs(f'k{k}',exist_ok=True)
    for f in range(k):
        tr=[i for i in range(1027) if fold[pid[i]]!=f]; te=[i for i in range(1027) if fold[pid[i]]==f]
        open(f'k{k}/tr{f}.arff','w').write(header+'\n'+'\n'.join(data[i] for i in tr)+'\n')
        open(f'k{k}/te{f}.arff','w').write(header+'\n'+'\n'.join(data[i] for i in te)+'\n')
        open(f'k{k}/te{f}.idx','w').write('\n'.join(map(str,te)))
    print(k,[sum(1 for p in pats if fold[p]==f) for f in range(k)], collections.Counter(fold[p] for p in A))
