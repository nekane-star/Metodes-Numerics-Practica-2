'Que farem?'
# Per canviar del moviment de la terra respecte al sol farem un canvi de SR:
#   1- Canviarem la sot de centrada al sol a centrada a la terra (rs=-rt)
#   2- Introduirem l'inclinació del eix (Haurem d'aplicar una matriu de rotació sobre l'eix X)
#   3- Afegirem la rotació de la terra
#   4- Situarem al nostre observador (segurament latitud i longitud sera el mes facil)

import numpy as np

#Per la simulació del Sol al cel necessitarem saber el moviment de la Terra respecte al Sol, aixi que importem el fitxer del codi on es simula
import Simulacio_orbita_Terra as sot
'1. Pasem a un SR on la Terra es el centre'
#A sot tenim definit Y amb els vectors posició de cada astre
S=sot.Sol  #Aquesta era la solució final per RK-4 amb h=0.01
Y=S[1]
#Y és un cub de dades que esta ordenat com Y[temps,astre,variable]
    #ordre dels astre: 0=Sol; 1=Terra, 2=Lluna; 3=Mart
    #ordre de les variables: 0=Rx,1=Vx,2=Ry,3=Vy,4=Rz,5=Vz

#El vector dels dos SR (terra i sol) és rs-rt
rs=Y[:,0,[0,2,4]]
rt=Y[:,1,[0,2,4]]

R=rs-rt #Tenim un vector que relaciona terra i sol per cada instant de temps

#Ara definirem la funció que transforma els vectors 
def trans(r_s,R):
    r=r_s+R
    return r 

#Fem el bucle per transformar totes les posicions
posicions=[] #Aqui ficarem els nous vectors posicions per a cada planeta i cada instant de temps
for i in range(len(sot.astres)):
    ri=Y[:,i,[0,2,4]]
    r_t=trans(ri,R)
    posicions.append(r_t)

posicions=np.array(posicions) #hem transformat la llista en un array 
print(posicions[0,0,:])

#Aquesta simulació no te en compte la rotació de la Terra respecte al seu eix, aixì que caldra afegir-la

#Algunes dades que podem necessitar
T=23.93 #h és el periode de rotació de la Terra sobre el seu eix
omega= 2*np.pi/T #rad és la velocitat angular
Rt=6.357e6 #m és el radi de la Terra



#Necessitarem decidir on es troba la casa perque depenent de la localització pot variar. Farem servir latitud i longitud
latitud= 3
longitud= 5

