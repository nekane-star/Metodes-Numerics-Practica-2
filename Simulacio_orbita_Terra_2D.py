import numpy as np
import matplotlib.pyplot as plt

#Constants de normalització
G = 6.67430e-11  #ct gravitació universal
l0 = 1.495978707e11  #distancia mitjana terra-sol (m)
Ms = 1.98847e30  #Massa del sol (kg)
t0 = np.sqrt(l0**3 / (G * Ms)) 

# masses normalitzades: 0:Sol, 1:Venus, 2:Terra, 4:Mart
astres = ["Sol", "Venus", "Terra", "Mart"]

mt = 5.9722e24
ml = 7.348e22

M = np.array([Ms, 4.867e24, mt+ml, 6.4171e23])/Ms  #relació de masses amb la solar (sol te massa 1, i la resta fraccions)
exc = [0, 0.00677672, 0.01671123, 0.09339410] #excentritats en les òrbites respecte el sol, la de la Terra correspon al baricentre Terra-Lluna
semieixos = [0.0, 0.72333566, 1.00000261, 1.52371034] #semieix major en UA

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
#Al considerar òrbites el·líptiques, ara són més complicades
#Considerem que tots els astres es troben en el mateix pla orbital (z=0) i que comencen al periheli (E=0)

def condicions_inicials():
    Y0 = np.zeros((len(astres), 6), dtype=float) #creem una matriu buida per anar posant els valors

    #SOL, a l'origen i en repòs
    Y0[0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    #VENUS al periheli
    a_v, e_v = semieixos[1], exc[1]
    rx_v = a_v*(1-e_v)
    vy_v = np.sqrt((1.0+e_v)/(a_v*(1-e_v)))
    Y0[1] = [rx_v, 0.0, 0, vy_v, 0.0, 0.0]

    #TERRA al periheli (considerem el baricentre Terra-Lluna)
    a_t, e_t = semieixos[2], exc[2]
    rx_t = a_t*(1-e_t)
    vy_t = np.sqrt((1+e_t)/(a_t*(1-e_t)))
    Y0[2] = [rx_t, 0.0, 0.0, vy_t, 0.0, 0.0]

    #MART al periheli
    a_m, e_m = semieixos[3], exc[3]
    rx_m = a_m*(1-e_m)
    vy_m = np.sqrt((1.0+e_m)/(a_m*(1-e_m)))
    Y0[3] = [rx_m, 0.0, 0, vy_m, 0.0, 0.0]

    return Y0


"""
Solució amb Runge-Kutta 4
"""

#discretització
num_voltes = 1  #escollim quantes voltes la Terra al Sol volem que faci
llista_h = [0.1, 0.05, 0.001]
Sol=[] #En aquesta llista introduirem els Ys per despres poder fer calculs amb aquests
for h in llista_h: #provem per diferents discretitzacions

    #Condicions inicials per a una òrbita el·líptica, comencem al periheli
    #Rx_0, Vx_0, Ry_0, Vy_0 = 1.0-e, 0.0, 0.0, np.sqrt((1+e)/(1-e))
    tau = 0.0
    Y = condicions_inicials() #realment no seria necessari definir una funcio pero aixi queda mes ordenat

    periodes = num_voltes * 2 * np.pi * np.sqrt(semieixos[2]**3)  #un any terrestre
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
    #volem saber a quin temps s'atura
    print(f"La simulació amb h={h} s'ha aturat a tau={tau:.3f} (temps real: {tau*t0 /86400:.3f} dies).")

    #Representem gràficament l'òrbita
    plt.figure(figsize=(7, 7))
    colors = ["gold","turquoise", "peru", "crimson"]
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
    print(f"{nom:6s}: a = {a_sim:.6f}, error a = ({err_a:.4f} %), e = {e_sim:.6f}, error e = ({err_e:.4f} %)")


#comprovem la simulació per les diferents discretitzacions:
for i in range(len(Sol)):
    print(f"Per h={llista_h[i]}:")
    Yh = Sol[i]
    pos = Yh[:, :, [0, 2, 4]] #Agafem, de cada astre, per totes les passes, els indexs 0:Rx, 2:Ry, 4:Rz

    #els astres segueixen l'ordre 0:Sol, 1:Venus, 2:Terra, 3:Mart
    comprovacio("Venus", pos[:, 1] - pos[:, 0], semieixos[1], exc[1])
    comprovacio("Terra", pos[:,2] - pos[:, 0], semieixos[2], exc[2])
    comprovacio("Mart", pos[:, 3] - pos[:, 0], semieixos[3], exc[3])
