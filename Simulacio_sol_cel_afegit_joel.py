'Que farem?'
# Per canviar del moviment de la terra respecte al sol farem un canvi de SR:
#   1- Canviarem la sot de centrada al sol a centrada a la terra (rs=-rt)
#   2- Introduirem l'inclinació del eix (Haurem d'aplicar una matriu de rotació sobre l'eix X)
#   3- Afegirem la rotació de la terra
#   4- Situarem al nostre observador (segurament latitud i longitud sera el mes facil)

import numpy as np
import matplotlib.pyplot as plt

# Per la simulació del Sol al cel necessitarem saber el moviment de la Terra respecte al Sol, aixi que importem el fitxer del codi on es simula
import Simulacio_orbita_Terra as sot

'1. Pasem a un SR on la Terra es el centre'
S = sot.Sol  # Aquesta era la solució final per RK-4 amb h=0.01
Y = S[1]

rs = Y[:, 0, [0, 2, 4]]
rt = Y[:, 1, [0, 2, 4]]

# Vector de la Terra al Sol (per restar-lo a cada astre i centrar en la Terra)
R = rs - rt

def trans(ri, rt_vec):
    return ri + rt_vec

posicions = []
for i in range(len(sot.astres)):
    ri = Y[:, i, [0, 2, 4]]
    r_t = trans(ri, R)
    posicions.append(r_t)

posicions = np.array(posicions)  # (n_astres, n_temps, 3)

'2. Introduim inclinació al eix de la Terra'
inc = 23.44  # º és l'angle que volem inclinar el sistema
inc_rad = np.deg2rad(inc) # s'ha de passar a radians!

m = []
for k in range(3):
    fila = []
    for j in range(3):
        fila.append(0.0)
    m.append(fila)

m[0][0] = 1.0
m[1][1] = np.cos(inc_rad)
m[1][2] = np.sin(inc_rad)
m[2][1] = -np.sin(inc_rad)
m[2][2] = np.cos(inc_rad)
m = np.array(m)

def rot(p):
    return np.dot(p, m)

posicio_rotada = []
for i in range(posicions.shape[0]):
    nova_posi = rot(posicions[i, :, :])
    posicio_rotada.append(nova_posi)

posicio_rotada = np.array(posicio_rotada)  # (n_astres, n_temps, 3)


# Dades
T = 23.93  # h, Periode de rotació de la Terra sobre el seu eix
omega = 2 * np.pi / T  # rad/h, és la velocitat angular
Rt = 6.357e6  # m, és el radi de la Terra

# Necessitarem decidir on es troba la casa, agafem latitud/longitud de catalunya perque som aixi (trobat google)
latitud = 41.55 
longitud = 2.11 

'3. Afegim la rotació de la terra'
temps_h = np.array(sot.taus) * sot.t0 / 3600.0  # hores des de l'inici de la simulació (no adimensionalitzades)
lon_rad = np.deg2rad(longitud) #passem la longitud a radians perq ho farem servir per calculs

#definim una matriu de rotació diferent a la de la Nekane (m'agrada més una funció per poder posar diferents angles)
#aquesta matriu de rotació hauria de representar la rotació de la terra sobre l'eix z (que teoricament coincideix amb el eix polar de la terra gracies al pas 2)
def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0],[s,  c, 0.0],[0.0, 0.0, 1.0]])


# Vector Sol vist des de la Terra
sol_eq = posicio_rotada[0, :, :] 
sol_ecef = np.zeros_like(sol_eq)

#k es l'index i t_h el instant de temps en temps_h
#es dificil d'explicar amb comentaris, pero basicament "theta" es com de rotat esta la nostra casa del sol, per aixo esta multiplicat per omega (v angular terra)
# el signe menys d'omega es perq, segons google, la rotacio es antihoraria. La suma de lon_rad es per desplaçar l'angle cap a catalunya (sino estariem sempre com al mig de la terra)
#despres simplement fem multiplicacio de matrius per obtenir la posicio del sol respecte la casa de catalunya (o sigui, lligat a la rotació terrestre)
for k, t_h in enumerate(temps_h):
    theta = -omega * t_h + lon_rad
    sol_ecef[k] = np.dot(rot_z(theta), sol_eq[k])



'4. Coordenades horitzontals locals (Est, Nord, Zenit)'
lat_rad = np.deg2rad(latitud) #pasem latitud a radians per poder fer calculs

#a continuació. ens definim un sistema de referencia des de la casa de catalunya (base ortonormal btw)
#est apunta cap a on surt el sol, nord cap al nord geografic i el "zenit" aquest es un vector que apunta directament cap a dalt (cel). Les formules me las ha donat gemini, sembla que estan bé pero cuidado
u_est = np.array([-np.sin(lon_rad), np.cos(lon_rad), 0.0]) 
u_nord = np.array([-np.sin(lat_rad) * np.cos(lon_rad), -np.sin(lat_rad) * np.sin(lon_rad),np.cos(lat_rad)])
u_zenit = np.array([np.cos(lat_rad) * np.cos(lon_rad),np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)])

#normalitzem el vector del sol vist des de la terra
v_norm = np.linalg.norm(sol_ecef, axis=1, keepdims=True)
sol_dir = sol_ecef / np.where(v_norm == 0, 1.0, v_norm) #np.where fa que, si el vector normalitzat es 0 per alguna rao, retorna 1.0, sino retorna el vector que toca (per evitar divisons entre 0)

#projectem el vector normalitzat en la nova base
comp_est = np.dot(sol_dir,u_est)
comp_nord = np.dot(sol_dir, u_nord)
comp_zenit = np.dot(sol_dir, u_zenit)

#aquestes seguents linies son 100% fetes per calude, perq no sabia com graficar aixo amb la nova base
#pel que he entes, hem de calcular l'elevació del sol respecte el nostre punt de referencia
#a la grafica veiem com de vegades tenim elevacio positiva i altres cops negativa. Positiva = veiem el sol; negativa = es de nit
#sembla que ho hem fet bastant be, perque podem veure com de vegades el dia dura mes i altres vegades la nit dura mes (son les estacions!)
elevacio_deg = np.rad2deg(np.arcsin(np.clip(comp_zenit, -1.0, 1.0)))
azimut_deg = (np.rad2deg(np.arctan2(comp_est, comp_nord)) + 360.0) % 360.0

plt.plot(temps_h / 24.0, elevacio_deg)
plt.axhline(0.0, linestyle="--")
plt.xlabel("Temps (dies)")
plt.ylabel("Elevació solar (º)")
plt.show()


