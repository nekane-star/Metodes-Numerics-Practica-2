'Que farem?'
# Per canviar del moviment de la terra respecte al sol farem un canvi de SR:
#   1- Canviarem la sot de centrada al sol a centrada a la terra (rs=-rt)
#   2- Introduirem l'inclinació del eix (Haurem d'aplicar una matriu de rotació sobre l'eix X)
#   3- Afegirem la rotació de la terra
#   4- Situarem al nostre observador (segurament latitud i longitud sera el mes facil)

import numpy as np
import matplotlib.pyplot as plt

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
#Ara ho tenim tot pasat al SR de la Terra i sera més facil simular el moviment dels astres al cel

'2.Introduim inclinació al eix de la Terra'
#Ara mateix la Terra orbita en el pla z=0 i te un eix Z perpendicular a aquesta orbita, si afegissim una rotació ara seria sobre l'eix perpendicular però la terra gira sobre un eix una mica inclinat aixi que caldra inclinar-lo
#Girem tot el sistema de referencia perque el nou eix Z sigui l'eix de rotació

inc=23.44 #º és l'angle que volem inclinar el sistema

#Fem una matriu de rotacio
m=[]
for k in range(3):
    k=[]
    for j in range(3):
        k.append(0.0)
    m.append(k) #Això es una matriu 3x3 buida que ara haurem d'omplir

m[0][0]=1
m[1][1]=np.cos(inc)
m[1][2]=np.sin(inc)
m[2][1]=-np.sin(inc)
m[2][2]=np.cos(inc)

def rot(p): #Aquesta funcio rota un vector
    r_r=np.dot(p,m)
    return r_r

posicio_rotada=[]
for p in range(len(posicions)): #Aquest bucle rota tots els vectors posició que tenim
    nova_posi=rot(posicions[p,:,:])
    posicio_rotada.append(nova_posi)

posicio_rotada=np.array(posicio_rotada) #Ara tenim la llista de posicions amb els eixos inclinats i podem aplicar la rotació de la terra

temps=sot.taus
posiciox=Y[:,0,2]
posicioy=Y[:,0,4]
plt.plot(posiciox,posicioy)
plt.show()

#Aquesta simulació no te en compte la rotació de la Terra respecte al seu eix, aixì que caldra afegir-la

#Algunes dades que podem necessitar
T=23.93 #h és el periode de rotació de la Terra sobre el seu eix
omega= 2*np.pi/T #rad és la velocitat angular
Rt=6.357e6 #m és el radi de la Terra



#Necessitarem decidir on es troba la casa perque depenent de la localització pot variar. Farem servir latitud i longitud
latitud= 3
longitud= 5

