import numpy as np
import matplotlib.pyplot as plt

# Constants per normalitzar
G = 6.67430e-11
l0 = 1.495978707e11
Ms = 1.98847e30
t0 = np.sqrt(l0**3 / (G * Ms))  # s
ANY = 365.25 * 86400 / t0  # ~ 2*pi

"""
Definim les funcions, NOMÉS TERRA-SOL
"""

#definim una funció que calculi R'' amb la llei de gravitacio universal
def acceleracions(r):
    norma = np.linalg.norm(r) #fem el mòdul del vector posició
    return -r / (norma**3)

#definim una funció que ens retorni la derivada de Y respecte tau = (dRx/dtau, dVx/dtau...)
def f(tau, Y):
    Rx, Vx, Ry, Vy = Y #per aplicar la funció haurem de definir Y com una llista o un array que tingui els valors dels vectors posició i velocitats
    r = np.array([Rx, Ry], dtype=float)
    ax, ay = acceleracions(r) #apliquem la llei de gravitacio universal
    return np.array([Vx, ax, Vy, ay], dtype=float) #ens retorna un array amb els valors de les velocitats i les acceleracions (1res i 2nes derivades de R)

#Definim la funció per aplicar Runge-Kutta 4
def rk4_pas(tau_n, Y_n, h):
    k1 = f(tau_n, Y_n)
    k2 = f(tau_n + 0.5 * h, Y_n + 0.5 * h * k1)
    k3 = f(tau_n + 0.5 * h, Y_n + 0.5 * h * k2)
    k4 = f(tau_n + h, Y_n + h * k3)

    Y_nou = Y_n + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4) #ens dona el següent valor calculat amb aquest mètode
    tau_nou = tau_n + h
    return tau_nou, Y_nou

#Comprovació de la discretització (per mirar li l'error en l'energia i el moment angular és suficientment petit)
def energia_especifica(Y):
    #Energia mecànica específica (per unitat de massa de la Terra) d'un estat Y=[Rx, Vx, Ry, Vy]
    Rx, Vx, Ry, Vy = Y[:,0], Y[:,1], Y[:,2], Y[:,3]
    r = np.sqrt(Rx**2 + Ry**2)
    v2 = Vx**2 + Vy**2
    K = 0.5 * v2
    U = -1.0 / r
    return K + U

def moment_angular(Y):
    #Component z del moment angular específic (Lx=0, Ly=0 en el pla XY) per a Y=[Rx, Vx, Ry, Vy].
    Rx, Vx, Ry, Vy = Y[:,0], Y[:,1], Y[:,2], Y[:,3]
    return Rx * Vy - Ry * Vx

"""
Solució amb Runge-Kutta 4
"""
e=0.0167 #excentritat de la Terra
a=1 #en UA
#discretització
num_voltes = 1  #escollim quantes voltes al Sol volem que faci

for h in [0.5, 0.05, 0.01]: #provem per diferents discretitzacions

    #Condicions inicials per a una òrbita el·líptica, comencem al periheli
    Rx_0, Vx_0, Ry_0, Vy_0 = 1.0-e, 0.0, 0.0, np.sqrt((1+e)/(1-e))
    tau = 0.0
    Y = np.array([Rx_0, Vx_0, Ry_0, Vy_0], dtype=float)

    periodes = num_voltes *2*np.pi* np.sqrt(a**3) #perquè l'orbita és circular el període és T=2pi*arrel(a^3)
    n_p = int(periodes/h)

    #creem llistes per guardar els valors de tau i Y en cada pas
    taus = [tau]
    Ys = [Y]
    for _ in range(n_p):
        tau, Y = rk4_pas(tau, Y, h) #calculem les solucions amb RK4 per cada pas de temps

        taus.append(tau)
        Ys.append(Y)

    Ys = np.array(Ys) #el convertim en un array
    E = energia_especifica(Ys)
    Lz = moment_angular(Ys)

    #calculem l'error absolut màxim
    dE_max = np.max(np.abs(E - E[0]))
    dLz_max = np.max(np.abs(Lz - Lz[0]))

    print(f"Per h={h}: Error en E màxim = {dE_max:.3e} i Error en Lz màxim = {dLz_max:.3e}")
    
    #Representem gràficament l'òrbita
    plt.figure(figsize=(6, 6))
    plt.plot(Ys[:, 0], Ys[:, 2], color= 'darkcyan', label=f"Òrbita el·líptica Terra, h={h}") #representem nomes les columnes de Rx i Ry
    plt.plot(0, 0, "yo", markersize=10, label="Sol")

    plt.axis('equal') #molt important perquè sinó els eixos s'ajusten i no veiem l'el·lipse

    plt.xlabel(r"$R_x$ (UA)")
    plt.ylabel(r"$R_y$ (UA)")

    plt.tick_params(top=True, right=True, direction='in')
    plt.legend(loc='upper right')
    plt.show()
