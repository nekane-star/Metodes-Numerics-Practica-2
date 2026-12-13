'Que farem?'
# Per canviar del moviment de la terra respecte al sol farem un canvi de SR:
#   1- Canviarem la sot de centrada al sol a centrada a la terra (rs=-rt)
#   2- Introduirem l'inclinació del eix (Haurem d'aplicar una matriu de rotació sobre l'eix X)
#   3- Afegirem la rotació de la terra
#   4- Situarem al nostre observador (segurament latitud i longitud sera el mes facil)



import numpy as np
#Per la simulació del Sol al cel necessitarem saber el moviment de la Terra respecte al Sol, aixi que importem el fitxer del codi on es simula
import Simulacio_orbita_Terra as sot
#Aquesta simulació no te en compte la rotació de la Terra respecte al seu eix, aixì que caldra afegir-la

#Algunes dades que podem necessitar
T=23.93 #h és el periode de rotació de la Terra sobre el seu eix
omega= 2*np.pi/T #rad és la velocitat angular
Rt=6.357e6 #m és el radi de la Terra



#Necessitarem decidir on es troba la casa perque depenent de la localització pot variar. Farem servir latitud i longitud
latitud= 3
longitud= 5

