'Simulació plaques solars'

import matplotlib.pyplot as plt
import numpy as np

#Afegim la simulació del Sol al cel perque la necessitarem per fer els calculs
import Simulacio_sol_cel_afegit_joel as ssc
import Simulacio_orbita_Terra_2D as sot

'Que cal fer?'
#S'ha de trobar l'irradiancia solar (depen de la hora i del dia donat que depen del angle amb la vertical i de la distancia Sol-Terra)
#S'ha de saber el rendiment de les plaques
#S'ha de calcular la potencia recollida a cada instant
#S'ha de calcular la potencia recollida en tot l'any

#Això son els calculs per un panell, si volem mes panells s'ha de mirar la localització de cada panell i calcular la potencia instantania i la recollida per cadascun (suposo que no varia molt i que simplement podem multiplicar pel nombre de panells)

'Rendiment de les plaques'

#Dades que ens dona l'enunciat
Pmax=40 #W (potencia maxima que aconsegueixen les plaques)
Ie=1e3 #W/m^2 (Radiació vertical a la qual aconsegueix aquesta potencia)
A=2 #m^2 (Superficie de una placa)

#Calcul del rendiment
nu=Pmax/(A*Ie)

'Irradiancia del sol'
r=ssc.posicions_sol #A ssc teniem un array amb la posicio del sol respecte la terra en cada instant de temps. El modul de cada r donara R la distancia de la terra al sol
dist= np.linalg.norm(r,axis=1) #Aixo normalitza els vectors (esta copiat de sot i la explicació de com funciona ja esta allà) (axis es perque el modul sigui de cada fila, es a dir, una distancia per cada temps)
#Aquesta distancia que hem trobat segueix la normalització de sot, de manera que esta en UA (1UA es la distancia mitjana en un any entre el Sol i la Terra)

#La irradiancia del sol no es la mateixa a l'atmosfera que a la superficie terrestres, donat que l'atmosfera pot atenuar aquesta. Primer calcularem l'irradiancia a l'atmosfera i despres a la superficie
C=1361 #W/m^2 Constant de radiació solar total

Iat=C/dist**2 #W/m^2 (considerant R0=1) 

#Un cop atravesa l'atmosfera hi ha 3 tipus de radiació: directa, difusa i reflectida. La directa es la que va directament des de l'atmosfera a la placa, la difusa es veu refractada pels nuvols i la reflectica és la que es reflecteix al terra.
#En aquest model nomès es considerarà la directa, donat que les altres no aporten molt al total i fan molt mès complexa la simulació (depenen en gran mesura del terreny i les condicions meteorologiques).
#Farem servir la formula Idir=tau^(AM)

tau=0.55 #Es la transmisivitat atmosferica, depen de l'humitat, la contaminació i els nuvols. Per no sobre complicar la simulació escollim la representativa per climes humids o amb contaminació, i asumirem que no varia en els dies

#Per AM necesitem el angle zenital (respecte la vertical de la casa) però nosaltres tenim calculat el de l'horitzontal aixi que caldra arreglar-lo
alpha=ssc.elevacio #Angles respecte l'horitzontal

#Ara pasem a l'angle respecte la vertical
theta=[]
for a in alpha:
    t=90-a
    theta.append(t)

#theta esta en graus i l'ahurem de pasar a radiants
theta_rad = np.deg2rad(theta)

AM=1/np.cos(theta_rad) 
#Fixem-nos que hi ha alpha negatius (ja ho diu a ssc) que es refereixen a la nit. Aixo fa que theta>90 i que el cosinus sigui negatiu i dona errors al calcul que haurem de solucionar


#Ara que tenim les variables per l'atenuació i la irradiancia a l'atmosferica podem calcular l'irradiancia directe (que considerem la total a la placa)
Idir_tot=[]
for (iat,am) in zip(Iat,AM):
    idir=iat*tau**am
    Idir_tot.append(idir)


Idir=[]
#Ara intentem solucionar l'error que hem arrosegat amb els alpha negatius
for (a,i) in zip(alpha,Idir_tot):
    if a<=0:
        i=0
    else:
        i=i
    Idir.append(i)
    
print(max(Idir))
'Potencia de cada intant'
P=[] #Amb Idir la irradiancia que arriba a la placa i theta l'angle amb la vertical
for (i,t) in zip(Idir,theta_rad):
    p=nu*A*i*np.cos(t)
    if p<0:
        p=0
    else:
        p=p
    P.append(p)

P=np.array(P)

'Per comprovar que surt be graficarem un dia'
#Els dies i el temps ja es van calcular a ssc

dies=ssc.dies
temps=ssc.temps_h

#escollim un dia
dia=80
filtre=(dies == dia) #Aquest filtre aplicat a un array fara que el array sigui True i False. Si ho posem entre claudators nomes es mostraran els valors de true
print(type(filtre))

#Fem els temps i p d'aquest dia
temps_d=temps[filtre]
temps_b=temps_d-24*dia #L'altre temps eren hores acumulades aixi que restem les hores que s'havien acumulat fins aquest dia i aixi surt en funcio de 24 h
P_d=P[filtre]

#Grafiquem
plt.plot(temps_b,P_d)
plt.scatter(temps_b,P_d)
plt.show()

'Grafica de acumulació'
#Per veure el consum total farem una grafica amb la potencia que es va acomulant al llarg de l'any (contant que no es gastes res)
P_ac=[] #Potencia acumulada fins un cert instant de temps
P_ac.append(P[0])

for i in range(len(P)):
    pi=P[i]+P_ac[i]
    P_ac.append(pi)

#El primer element ens surt repetit aixi que el treiem
P_ac.remove(P[0])
plt.plot(temps,P_ac)
plt.ylabel('P')
plt.xlabel('hores')
plt.show()

#Per la grafica ens anira millor dies que hores aixi que haurem d'afegir un filtres sobre P
#guardem el valor maxim de cada dia en una nova llista
P_dies=[] #Potencia acumulada fins un cert dia

P_ac=np.array(P_ac) #Pel bucle d'abaix cal que pasem P_ac d'una llista a un array de numpy, sino dona error

for dia in dies:
    filtr=(dies==dia)
    p_ll=P_ac[filtr]
    p=max(p_ll)
    P_dies.append(p)


#Marquem les estacions perque aixi podrem veure en quina estacio augmenta mes exponencialment
d_imp=ssc.dies_importants
noms=ssc.noms
colors=['blue','green','yellow','brown']
for i in range(len(d_imp)):
    dia=d_imp[i]
    plt.axvline(dia,label=noms[i],color=colors[i])
plt.plot(dies,P_dies)
plt.ylabel('P')
plt.xlabel('dies')
plt.legend()
plt.show()

#Fare el mateix pero en comptes de la potencia acumulada fins aquell dia, la potencia acumulada cada dia, aa veure si es veuen les diferencies entre estacions
P_acd=[] #Llista per la potencia acumulada en un dia
for dia in dies:
    filtr=(dies==dia)
    p_ll=P[filtr]
    p=np.sum(p_ll)
    P_acd.append(p)


for i in range(len(d_imp)):
    dia=d_imp[i]
    plt.axvline(dia,label=noms[i],color=colors[i])
plt.plot(dies,P_acd)
plt.ylabel('P')
plt.xlabel('dies')
plt.legend()
plt.show()

print('fin')