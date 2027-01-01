import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime #aquesta llibreria conté els dies en temps julià


#Constants de normalització
G = 6.67430e-11  #ct gravitació universal
l0 = 1.495978707e11  #distancia mitjana terra-sol (m)
Ms = 1.98847e30  #Massa del sol (kg)
t0 = np.sqrt(l0**3 / (G * Ms)) 

# masses normalitzades: 0:Sol, 1:Mercuri, 2:Venus, 3:Terra, 4:Mart, 5:Jupiter, 6:Saturn, urà i neptú no que estan molt lluny
astres = ["Sol", "Mercuri", "Venus", "Terra", "Mart", "Jupiter", "Saturn"]
mt = 5.9722e24
ml = 7.348e22

M = np.array([Ms, 3.3011e23, 4.867e24, mt+ml, 6.4171e23, 1.8982e27, 5.6834e26])/Ms  #relació de masses amb la solar (sol te massa 1, i la resta fraccions)

"""
Definim les funcions
"""
#definim una funció que calculi R'' amb la llei de gravitacio universal
def acceleracions(r):
    #definirem més tard que r és una matriu 5x3 que conté [Rx,Ry,Rz] de cada astre
    a = np.zeros_like(r) #creem una matriu buida de la mateixa mida que la de les posicions
    for i in range(len(M)):
        for j in range(len(M)): #aixi s'executa per totes les combinacions d'astres possibles
            if i != j: #apliquem la fórmula només quan i i j són diferents
                norma = np.linalg.norm(r[j] - r[i]) #fem el mòdul de la diferència de vectors posició (distancia de l'ecuador entre els dos astres)
                a[i] += M[j] * (r[j] - r[i]) / norma**3 #sumem a la fila i (que correspon a l'astre de la posicio i) l'acceleracio que li provoca l'astre j
    return a #quan s'hagi executat per totes les combinacions, tindrem l'acceleració resultant que rep cada astre en cada eix


#definim una funció que ens retorni la derivada de Y respecte tau = (dRx/dtau, dVx/dtau...)
def f(tau, Y):
    #Y te 4 files (una per astre) i 6 columnes [Rx,Vx,Ry,Vy,Rz,Vz]
    r = Y[:, [0, 2, 4]] #agafem només Rx, Ry, Rz
    a = acceleracions(r) #apliquem la llei de gravitacio universal, ens calcula R'' per cada component

    dY = np.zeros_like(Y, dtype=float) #fem una matriu per guardar els valors de la derivada de Y

    dY[:, 0] = Y[:, 1] #volem la derivada de Rx que és Vx, per això agafem la columna 1 de la matriu Y
    dY[:, 1] = a[:, 0] #volem la derivada de Vx, que correspon a la columna 0 de la matriu a
    dY[:, 2] = Y[:, 3] #el mateix raonament que abans però amb l'eix y
    dY[:, 3] = a[:, 1]
    dY[:, 4] = Y[:, 5] #el mateix raonament que abans però amb l'eix z
    dY[:, 5] = a[:, 2]
    return dY
    #ens retorna un array amb els valors de les velocitats i les acceleracions (1res i 2nes derivades de R)

#Definim la funció per aplicar Runge-Kutta 4
def rk4_pas(tau_n, Y_n, h):
    k1 = f(tau_n, Y_n)
    k2 = f(tau_n + 0.5 * h, Y_n + 0.5 * h * k1)
    k3 = f(tau_n + 0.5 * h, Y_n + 0.5 * h * k2)
    k4 = f(tau_n + h, Y_n + h * k3)

    Y_nou = Y_n + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4) #ens dona el següent valor calculat amb aquest mètode
    tau_nou = tau_n + h
    return tau_nou, Y_nou

"""
condicions inicials
"""

#Seguim els passos de la pagina https://ssd.jpl.nasa.gov/planets/approx_pos.html per tal de calcular les E
#E ens indica com d'inclinades estan les orbites respecte el pla de el·liptica Terra-Sol, i té en compte que no totes comencen al periheli

#copiem la Taula 1 de la web
#0:Mercuri, 1:Venus, 2:Terra, 3:Mart, 4:Jupiter, 5:Saturn, la primera fila son els valors inicials i la segona valors/segle, les 6 columnes són els elements [a, e, I, L, long. periheli, long. node]
elements = np.zeros((6, 2, 6))

elements[0,:,:] = ([0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593], [0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081])
elements[1,:,:] = ([0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255], [0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418])
elements[2,:,:] = ([1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0], [0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0])
elements[3,:,:] = ([1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891], [0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343])
elements[4,:,:] = ([5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909], [-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106])
elements[5,:,:] = ([9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448], [-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794])

#definim una funció que calculi els valors dels elements[a,e,...] quan ens trobem a una certa data
def elements_data(data):
    v0, variacions = elements[:,0,:], elements[:,1,:]
    if data is None: #perquè així posa 0 al Sol que no està a la taula
        T = 0.0
    else:
        T = (data - datetime(2027, 1, 1)).total_seconds() / (36525 * 24*3600) #dividim els segons transcorreguts entre els segons que dura un segle julià (36525 dies)
    return v0 + variacions * T

#utilitzem el mètode de Newton-Raphson per solucionar l'equació d'Euler
def resol_kepler(Mm, e, max_iter=1000):
    e_rad = np.rad2deg(e) #passem l'excentritat a graus perquè la Mm la tindrem en graus
    E = Mm + e_rad*np.sin(Mm) #fem una primera aproximació de E
    iteracions = 0
    #per tal d'evitar que el bucle s'aturi pel màxim d'iteracions i no perquè ha covergit fem un while en comptes d'un bucle for
    while abs(dE) > 1e-6 and iteracions < max_iter: #la toleràcia és de 1e-6, és el valor màxim que ha de valdre dE per considerar que ha convergit, posem un màxim d'iteracions per evitar bucles infinits
        dE = (Mm - (E - e*np.sin(E))) / (1 - e*np.cos(E)) #Calculem la correcció
        E += dE #actualitzem el valor de E
        iteracions += 1 #comptem una nova iteració

    if abs(dE) > 1e-6:
        print("El mètode no ha convergit")
    return E #en graus

def estat(i, massa, data):
    a, e, I, L, varpi, Om = elements_data(data)[i] # obtenim els elements orbitals del planeta i mitjançant la funció anterior (0:Venus, 1:Terra, 2:Mart)

    if data is None:
        E = 0.0 #periheli
    else:
        Mm = L - varpi #calculem amb la formula de la web la mitjana anòmala

        #fem que l'angle Mm es trobi entre -180 i 180:
        if Mm > 180:
            Mm -= 360 #així ens dona un angle negatiu no més petit de -180
        elif Mm < -180:
            Mm += 360 #ens dona un angle positiu no més gran de 180
        E = np.deg2rad(resol_kepler(Mm, e)) #calculem la E per Mm i una excentritat e, diferent per cada planeta

    #calculem la posició i velocitat al pla orbital del propi planeta (z=0)
    b = np.sqrt(1 - e**2)
    n = np.sqrt((1 + massa) / a**3)
    r_orb = np.array([a*(np.cos(E) - e), a*b*np.sin(E)]) #vector amb component x, y amb la forma (2, 1)
    v_orb = a*n/(1 - e*np.cos(E)) * np.array([-np.sin(E), b*np.cos(E)]) #vector amb component x, y

    #apliquem una matriu de rotació al pla de l'eclíptica, perquè així sabem la inclinació respecte el pla eclíptica Terra-Sol (la component z ja no és 0)
    w, O, I = np.deg2rad([varpi - Om, Om, I]) #definim les variables i les passem a radiants
    cw, sw, cO, sO, cI, sI = np.cos(w), np.sin(w), np.cos(O), np.sin(O), np.cos(I), np.sin(I) #definim les funcions trigonomètriques per simplificar càlculs
    R = np.array([[cw*cO - sw*sO*cI, -sw*cO - cw*sO*cI], [cw*sO + sw*cO*cI, -sw*sO + cw*cO*cI], [sw*sI, cw*sI]])

    #apliquem la matriu de rotació als vectors r_orb, v_orb, fent matriu*vector, es pot fer pq tenen formes (3, 2) * (2, 1):
    #volem que la 1a columna de R es multipliqui per la component x de r_orb i la 2a columna per la component y
    r_eul = np.dot(R, r_orb) #.dot és la multiplicació matricial
    v_eul = np.dot(R, v_orb)
    return r_eul, v_eul


def condicions_inicials(data=None):
    Y0 = np.zeros((len(astres), 6))

    for i in range(1, len(astres)):
        r, v = estat(i-1, M[i], data) #no contem el sol, els indexs dels astres es mouen una posicio i-1

        Y0[i, [0, 2, 4]] = r #posicions inicials R0x, R0y, R0z
        Y0[i, [1, 3, 5]] = v #velocitats inicials V0x, V0y, V0z

    return Y0

"""
Solució amb Runge-Kutta 4
"""

#discretització
num_voltes = 3  #posem que passin 3 anys terrestres perquè així podrem veure l'òrbita de Mart completa
llista_h = [0.1, 0.05, 0.001]
Sol=[] #En aquesta llista introduirem els Ys per despres poder fer calculs amb aquests
for h in llista_h: #provem per diferents discretitzacions

    #Condicions inicials per a una òrbita el·líptica
    tau = 0.0
    Y = condicions_inicials() #realment no seria necessari definir una funcio pero aixi queda mes ordenat

    periodes = num_voltes * 2 * np.pi * np.sqrt(elements[2,0,0]**3)  #un any terrestre
    n_p = int(periodes/h)

    #creem llistes per guardar els valors de tau i Y en cada pas
    taus = [tau]
    Ys = [Y]
    for _ in range(n_p):
        tau, Y = rk4_pas(tau, Y, h) #calculem les solucions amb RK4 per cada pas de temps

        taus.append(tau)
        Ys.append(Y)

    Ys = np.array(Ys) #el convertim en un array (array 3D de forma (nombre passos, astres, 6-variables))
    Sol.append(Ys)

    #Representem gràficament l'òrbita
    plt.figure(figsize=(7, 7))
    colors = ["gold", "deeppink", "turquoise", "peru", "crimson", "seagreen", "purple"]
    for idx, nom in enumerate(astres): #enumerate fa que tinguem les parelles de índex - element de la llista astres
      plt.plot(Ys[:, idx, 0]*l0, Ys[:, idx, 2]*l0, color=colors[idx], label=nom) #multiliquem per l0 per desnormalitzar
      plt.plot(Ys[0, idx, 0]*l0, Ys[0, idx, 2]*l0, "o", color=colors[idx], markersize=10)

    plt.axis("equal")
    plt.xlabel(r"$R_x$ (m)", fontsize=13)
    plt.ylabel(r"$R_y$ (m)", fontsize=13)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.tick_params(top=True, right=True, direction="in")
    plt.legend(loc="upper right", fontsize=12)
    plt.show()

"""
Gràfica 3D de les òrbites dels planetes per h=0.05 perquè no cal més per veure les òrbites
"""

fig = plt.figure()
ax = plt.axes(projection='3d') #indiquem que els eixos siguin en 3 dimensions

Y_h2 = Sol[2] #agafem la solució amb h=0.05

for idx, nom in enumerate(astres): #enumerate fa que tinguem les parelles de índex - element de la llista astres
      ax.plot(Y_h2[:, idx, 0]*l0, Y_h2[:, idx, 2]*l0, Y_h2[:, idx, 4]*l0, color=colors[idx], label=nom) #multiliquem per l0 per desnormalitzar, afegim la component z
      ax.plot(Y_h2[0, idx, 0]*l0, Y_h2[0, idx, 2]*l0, Y_h2[0, idx, 4]*l0, "o", color=colors[idx], markersize=10) #Sol


ax.set_xlabel(r"$R_x$ (m)", fontsize=13)
ax.set_ylabel(r"$R_y$ (m)", fontsize=13)
ax.set_zlabel(r"$R_z$ (m)", fontsize=13)
ax.tick_params(axis='x', labelsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.tick_params(axis='z', labelsize=12)

ax.tick_params(top=True, right=True, direction="in")
ax.legend(loc="upper right", fontsize=12)
plt.show()



"""
Comprovem si la simulació és correcta comparant els semieixos i excentricitats amb els teòrics
"""
def comprovacio(nom, r_rel, a_teo, e_teo):
    #calculem la distància fent el modul del vector posicio amb la funció linalg.norm
    d = np.linalg.norm(r_rel, axis=1) #si no posessim axis=1 faria el modul d'un macrovector amb tots els passos de temps, així li indiquem que faci el modul per cada fila, es a dir, per cada pas de temps.
    #obtenim el mòdul dels vectors posicio per tots els passos de temps, aixi calculem a i e utilitzant les distàncies màxima i mínima
    a_sim = (d.max() + d.min()) / 2 #el semieix major és la mitjana entre el periheli (distància minima) i l'afeli (distància mazima)
    e_sim = (d.max() - d.min()) / (d.max() + d.min()) #apliquem la definicio d'excentritat

    #calculem els errors relatius
    err_a = 100 * abs(a_sim - a_teo) / a_teo
    err_e = 100 * abs(e_sim - e_teo) / e_teo
    print(f"{nom}: a = {a_sim:.6f}, error a = ({err_a:.4f} %), e = {e_sim:.6f}, error e = ({err_e:.4f} %)")


#comprovem la simulació per les diferents discretitzacions:
for i in range(len(Sol)):
    print(f"Per h={llista_h[i]}:")
    Yh = Sol[i]
    pos = Yh[:, :, [0, 2, 4]] #Agafem, de cada astre, per totes les passes, els indexs 0:Rx, 2:Ry, 4:Rz

    #els astres segueixen l'ordre de la llista astres
    for k in range(1, len(astres)):
        comprovacio(astres[k], pos[:, k] - pos[:, 0], elements[k-1, 0, 0], elements[k-1, 0, 1])
