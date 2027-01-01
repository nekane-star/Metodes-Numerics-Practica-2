'Que farem?'
# Per canviar del moviment de la terra respecte al sol farem un canvi de SR:
# 1- Canviarem la sot de centrada al sol a centrada a la terra (rs=-rt)
# 2- Introduirem l'inclinació del eix (Haurem d'aplicar una matriu de rotació sobre l'eix X)
# 3- Afegirem la rotació de la terra
# 4- Situarem al nostre observador (segurament latitud i longitud sera el mes facil)

import numpy as np
import matplotlib.pyplot as plt

# Per la simulació del Sol al cel necessitarem saber el moviment de la Terra respecte al Sol, aixi que importem el fitxer del codi on es simula
import Simulacio_orbita_Terra_2D as sot


"""
1- Pasem a un SR on la Terra és el centre (geocèntric)
"""

Y = sot.Sol[2] #Aquesta era la solució final per RK-4 amb h=0.001

#Definim les posicions del Sol (corresponent a l'índex 0 dels astres) i de la Terra (index 2), i agafem les posicions 0:Rx, 2:Ry, 4:Rz
r_sol = Y[:, 0, [0, 2, 4]]
r_terra = Y[:, 2, [0, 2, 4]]

#El sistema de referència estava al Sol, llavors calculem la diferència entre els vectors per tal de definir el SR des de la Terra 
posicions_sol = r_sol - r_terra #ens dona un array amb la forma (passos de temps, 3-coordenades Rx Ry Rz)
#haurem de tenir en compte que la simulació comença al periheli, que correspon al dia 3 de gener més o menys

"""
2- Introduim inclinació a l'eix de la Terra = on es troba el Sol des de l'equador
"""
inc = 23.44 #graus, la rotació de la Terra es produeix amb aquest angle d'inclinació
inc_rad = np.deg2rad(inc) #podriem passar-ho a radiants fent *2*np.pi/360 pero és més comode utilitzar aquesta funció

#Matriu de rotació
def matriu_rot_x(theta): #gir al voltant de l'eix X (inclinació de la Terra)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

#aquesta matriu de rotació hauria de representar la rotació de la terra sobre l'eix z (que teoricament coincideix amb el eix polar de la terra gracies al pas 2)
def matriu_rot_z(theta): #gir al voltant de l'eix Z
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


#Per calcular la rotació d'un vector un angle inc respecte x, hem de fer matriu_rotació*vector, però posicions_sol té els vectors en files,
#llavors hem de multiplicar per la matriu transposada que es calcula amb .T
long_periheli = np.deg2rad(102.93768) #angle entre l'equinocci de primavera i el periheli (taula de JPL)
posicions_ecl = np.dot(posicions_sol, matriu_rot_z(long_periheli).T) #alineem l'orbita amb l'equinocci de primavera, per tal de que el sol estigui a l'equador a l'equinocci de primavera
posicio_inc = np.dot(posicions_ecl, matriu_rot_x(inc_rad).T) #inclinem l'eix de la terra

#np.dot multiplica cada vector (1,3) per la matriu (3,3), corresponent a cada passa de temps, obtenim un array (nombre de passes, 3-coordenades)


#Dades del període de rotació de la Terra sobre el seu eix i la velocitat angular de la Terra (omega)
T = 23.93447 #hores
omega = 2 * np.pi / T #rad/h

# Necessitarem decidir on es troba la casa, agafem latitud/longitud de catalunya perque som aixi (trobat google)
latitud = 41.55 #graus, si és positiva estem al nord
longitud = 2.11 #graus, si és positiva estem a l'est


"""
3- Afegim la rotació de la terra = com gira la Terra al llarg del temps i per tant com es mou el Sol
"""
#Donem uns valors de temps per a la simulacio, i caclulem la posicio per a cada instant

t_sim = np.array(sot.taus) * sot.t0 / 3600.0 #hores de la simulació
temps_h = np.arange(0, t_sim[-1], 1/30) #agafem un punt cada 2 minuts perque les grafiques quedin millor

posicio_inclinada = np.zeros((len(temps_h), 3)) #fem una matriu buida, les files son els temps i les columnes les posicions

for j in range(3):
    posicio_inclinada[:, j] = np.interp(temps_h, t_sim, posicio_inc[:, j]) #la interpolacio calcula quant valdria cada coordenada als instants nous traçant una recta entre els punts de la sim orbita Terra

dies = (temps_h / 24).astype(int) # Calculem a quin dia correspon cada passa de temps, ho necessitarem per la gràfica després

lon_rad = np.deg2rad(longitud) #passem la longitud a radians perq ho farem servir per calculs
lat_rad = np.deg2rad(latitud) #pasem latitud a radians per poder fer calculs


# Vector Sol vist des de la Terra
sol_eq = posicio_inclinada
sol_ecef = np.zeros_like(sol_eq) #aqui guardem la posicio del sol al llarg del temps tenint en compte la rotació de la terra (s'anomena Earth-Centered)

#k es l'index i t_h el instant de temps en temps_h
#es dificil d'explicar amb comentaris, pero basicament "theta" es com de rotat esta la nostra casa del sol, per aixo esta multiplicat per omega (v angular terra)
# el signe menys d'omega es perq, segons google, la rotacio es antihoraria. La suma de lon_rad es per desplaçar l'angle cap a catalunya (sino estariem sempre com al mig de la terra)
#despres simplement fem multiplicacio de matrius per obtenir la posicio del sol respecte la casa de catalunya (o sigui, lligat a la rotació terrestre)
for k, t_h in enumerate(temps_h):
    theta = -(np.deg2rad(102) + omega * t_h) #102º: temps a Greenwich el 3 de gener a les 00:00
    sol_ecef[k] = np.dot(matriu_rot_z(theta), sol_eq[k]) #apliquem el gir que fa la terra

"""
4. Coordenades horitzontals locals (Est, Nord, Zenit) = on veiem el Sol des de Catalunya
"""

#ens definim un sistema de referencia des de la casa de catalunya (base ortonormal btw)
#est apunta cap a on surt el sol, nord cap al nord geografic i el "zenit" aquest es un vector que apunta directament cap a dalt (cel).
u_est = np.array([-np.sin(lon_rad), np.cos(lon_rad), 0.0])
u_nord = np.array([-np.sin(lat_rad) * np.cos(lon_rad), -np.sin(lat_rad) * np.sin(lon_rad),np.cos(lat_rad)])
u_zenit = np.array([np.cos(lat_rad) * np.cos(lon_rad),np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)])

#normalitzem el vector del sol vist des de la casa
v_norm = np.linalg.norm(sol_ecef, axis=1, keepdims=True)
sol_dir = sol_ecef / np.where(v_norm == 0, 1.0, v_norm) #np.where fa que, si el vector normalitzat es 0 per alguna rao, retorna 1.0, sino retorna el vector que toca (per evitar divisons entre 0)

#projectem el vector normalitzat en la nova base
comp_est = np.dot(sol_dir,u_est) #quan no tenim matrius .dot fa el producte escalar, que ens permet calcular les components en la nova base
comp_nord = np.dot(sol_dir, u_nord)
comp_zenit = np.dot(sol_dir, u_zenit)


"""
5- Calculem l'elevació i l'azimut del Sol respecte a la nostra posició

Azimut = 0º nord, 90º est, 180º sud i 270º oest (correspon a com hem de girar el cos)
Elevació = 0º horitzo, 90º zenit i negativa de nit(correspon a com hem d'aixecar el cap)
"""


#pel que he entes, hem de calcular l'elevació del sol respecte el nostre punt de referencia
#a la grafica veiem com de vegades tenim elevacio positiva i altres cops negativa. Positiva = veiem el sol; negativa = es de nit
#sembla que ho hem fet bastant be, perque podem veure com de vegades el dia dura mes i altres vegades la nit dura mes (son les estacions!)

elevacio = np.rad2deg(np.arcsin(comp_zenit)) #la passem a graus perquè així ho veiem millor
azimut_rad = np.arctan2(comp_est, comp_nord) #el 2 fa que no es consideri la divisio, sino les dues components per separat, de manera que el codi sap a quin quadrant es troba l'angle
azimut = np.rad2deg(azimut_rad)
for i in range(len(azimut)):
    if azimut[i] <= 0: #no volem angles negatius
        azimut[i] = azimut[i] + 360

#GRÀFICA DE L'ELEVACIÓ DEL SOL AL LLARG DE L'ANY

#busquem l'elevació màxima de cada dia = posicio sol al migdia
elevacio_maxima = []
dies_complets = np.arange(dies[-1]) #fa una llista amb els dies 0,1,...sense arribar a l'últim dia

for dia in dies_complets:
    elevacions_dia = elevacio[dies == dia] #apliquem la condició que s'agafin només les dades d'elevacions corresponent a aquell dia
    elevacio_maxima.append(np.max(elevacions_dia)) #recollim l'elevació màxima del Sol per cada dia

#Representem l'elevació màxima al llarg de l'any
plt.plot(dies, elevacio, color = 'gold', alpha =0.3)
plt.plot(dies_complets, elevacio_maxima, color ='gold', label='Sol al migdia')
plt.axhline(0, label='Horitzó')

plt.xlabel("Temps (dies)", fontsize=13)
plt.ylabel("Elevació del Sol (º)", fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.tick_params(top=True, right=True, direction="in")
plt.legend(fontsize=12)
plt.show()



#GRÀFICA DE LA TRAJECTÒRIA QUE FA EL SOL AL CEL Elevació - azimut
plt.plot(azimut, elevacio, alpha =0.3)

# Dies que volem representar
dies_importants = [76, 169, 263, 352] #corresponents als equinoccis de primavera i tardor i els solsticis d'estiu i d'hivern
#hem de tenir en compte que a la simulacio hem començat al periheli (3 de gener mes o menys), llavors el 76 es el 17 de març (equinocci primavera)...

#noms dels dies
noms = ["Equinocci primavera", "Solstici estiu", "Equinocci tardor", "Solstici hivern"]


#Representem la trajectòria del Sol de cada dia
for i in range(len(dies_importants)):
    dia = dies_importants[i]
    plt.plot(azimut[dies==dia], elevacio[dies==dia], label=noms[i]) #apliquem la condicio de nomes agafar azimut i elevacio per als dies que coincideixin amb la llista de dies importants

plt.xlabel("Azimut (º)", fontsize=13)
plt.ylabel("Elevació del Sol (º)", fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.tick_params(top=True, right=True, direction="in")
plt.legend(loc='upper right', fontsize=12)
plt.show()
