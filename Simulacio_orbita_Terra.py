import numpy as np
import matplotlib.pyplot as plt

# Constants per normalitzar
G = 6.67430e-11  #cte gravitació universal
l0 = 1.495978707e11  #distancia mitjana terra-sol
Ms = 1.98847e30  #Massa del sol
t0 = np.sqrt(l0**3 / (G * Ms)) # escala de temps perque les formules siguin més simples

# masses normalitzades: 0:Sol, 1:Terra, 2:Lluna, 3:Mart
astres = ["Sol", "Terra", "Lluna", "Mart"]
M = np.array([Ms, 5.9722e24, 7.342e22, 6.4171e23])/Ms  #relació de masses amb la solar (sol te massa 1, i la resta fraccions)
exc = [0, 0.0167, 0.0549, 0.0934] #excentritats en les òrbites respecte el sol, la lluna respecte la Terra
semieixos = [0.0, 1.0, 3.844e8 / l0, 1.524] #semieix major en UA, el de la lluna es respecte la Terra

"""
Definim les funcions
"""
#definim una funció que calculi R'' amb la llei de gravitacio universal
def acceleracions(r):
    #r és una matriu 4x3 conte [Rx,Ry,Rz] de cada astre
    a = np.zeros_like(r) #creem una matriu buida de la mateixa mida que la de les posicions
    for i in range(len(M)):
        for j in range(len(M)): #aixi s'executa per totes les combinacions d'astres possibles
            if i != j: #apliquem la fórmula només quan i i j són diferents
                norma = np.linalg.norm(r[j] - r[i]) #fem el mòdul de la diferència de vectors posició (distancia de l'ecuador entre els dos astres)
                a[i] += M[j] * (r[j] - r[i]) / norma**3 # sumem a la fila i (que correspon a l'astre de la posicio i) l'acceleracio que li provoca l'astre j
    return a #quan s'hagi executat per totes les combinacions, tindrem l'acceleració resultant que rep cada astre en cada eix

#al haver-hi més planetes, ara necessitem les 3 direccions x, y, z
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
#Ara són més complicades, perquè hem de tenir en compte que la lluna gira en òrbita el·liptica respecte la Terra
#l'inclinacio de Mart??

def condicions_inicials():
    Y0 = np.zeros((len(astres), 6), dtype=float) #creem una matriu buida per anar posant els valors

    #SOL, a l'origen i en repòs
    Y0[0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    #TERRA al periheli
    a_t, e_t = semieixos[1], exc[1]
    rx_t = a_t*(1-e_t)
    vy_t = np.sqrt((1+e_t)/(a_t*(1-e_t)))
    Y0[1] = [rx_t, 0.0, 0.0, vy_t, 0.0, 0.0]

    #LLUNA al voltant de la Terra (posicio i velocitat relatives + les de la Terra)
    a_l, e_l = semieixos[2], exc[2]
    rx_l_rel = a_l*(1-e_l)   #només la distància Terra-Lluna
    vy_l_rel = np.sqrt(M[1]*(1+e_l)/(a_l*(1-e_l)))
    Y0[2] = [rx_t + rx_l_rel, 0.0, 0.0, vy_t + vy_l_rel, 0.0, 0.0]  # rx_t només aquí


    #MART al periheli, INCLINACIO 1.85º COM LA POSO???? en l'eix z també hi hauria inclinacio o comencen tots els planetes des de la mateixa posicio
    angle_m = 1.85 *(2*np.pi)/360 #rad
    a_m, e_m = semieixos[3], exc[3]
    rx_m = a_m*(1-e_m)
    vy_m = np.sqrt((1.0+e_m)/(a_m*(1-e_m)))
    Y0[3] = [rx_m, 0.0, 0, vy_m, 0.0, 0.0]

    return Y0


"""
Solució amb Runge-Kutta 4
"""

#discretització
num_voltes = 1  #escollim quantes voltes al Sol volem que faci

Sol=[] #En aquesta llista introduirem els Ys per despres poder fer calculs amb aquests
for h in [0.05, 0.01]: #provem per diferents discretitzacions

    #Condicions inicials per a una òrbita el·líptica, comencem al periheli
    #Rx_0, Vx_0, Ry_0, Vy_0 = 1.0-e, 0.0, 0.0, np.sqrt((1+e)/(1-e))
    tau = 0.0
    Y = condicions_inicials() #realment no seria necessari definir una funcio pero aixi queda mes ordenat

    periodes = num_voltes * 2 * np.pi * np.sqrt(semieixos[1]**3)  #un any terrestre
    n_p = int(periodes/h)

    #creem llistes per guardar els valors de tau i Y en cada pas
    taus = [tau]
    Ys = [Y]
    for _ in range(n_p):
        tau, Y = rk4_pas(tau, Y, h) #calculem les solucions amb RK4 per cada pas de temps

        taus.append(tau)
        Ys.append(Y)

    Ys = np.array(Ys) #el convertim en un array (array 3D de forma(nombre-passos,4-astres,6-variables))
    Sol.append(Ys)

    #Representem gràficament l'òrbita
    plt.figure(figsize=(7, 7))
    colors = ["gold", "darkcyan", "gray", "crimson"]
    for idx, nom in enumerate(astres):
      plt.plot(Ys[:, idx, 0], Ys[:, idx, 2], color=colors[idx], label=nom)
      plt.plot(Ys[0, idx, 0], Ys[0, idx, 2], "o", color=colors[idx], markersize=10)

    plt.axis("equal")
    plt.xlabel(r"$R_x$ (UA)")
    plt.ylabel(r"$R_y$ (UA)")

    plt.tick_params(top=True, right=True, direction="in")
    plt.legend(loc="upper right")
    plt.show()


"""
Gràfica per veure com la Lluna gira entorn la Terra, ja que sinó no es veu
"""
dist_tl = Ys[:, 2, :] - Ys[:, 1, :] #calculem el vector posicio Terra-Lluna

plt.plot(dist_tl[:, 0], dist_tl[:, 2], color="gray", label="Lluna")
plt.plot(0, 0, "o", color="darkcyan", label="Terra")

plt.axis("equal")
plt.title("Lluna respecte la Terra")
plt.xlabel(r"$R_x$ (UA)")
plt.ylabel(r"$R_y$ (UA)")

plt.tick_params(top=True, right=True, direction="in")
plt.legend(loc="upper right")
plt.show()
