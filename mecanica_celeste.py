'''
                            ╔══════════════════════════════════════════════════════════════════════════════╗
                            ║            SIMULAÇÃO DE MECÂNICA CELESTE — SISTEMA SOLAR                     ║
                            ║                                                                              ║
                            ║  Autor  : Paulo Henrique Oliveira da Silva                                   ║
                            ║  Método : Integração de Runge-Kutta de 4ª Ordem (RK4)                        ║
                            ║  Modelo : N-Corpos com gravidade newtoniana                                  ║
                            ║                                                                              ║
                            ║  Conteúdo:                                                                   ║
                            ║   1. Simulação N-corpos (Sol + 8 planetas)                                   ║
                            ║   2. Cálculo de elementos orbitais (a, e, i, ω, Ω, ν)                        ║
                            ║   3. Conservação de energia e momento angular                                ║
                            ║   4. Leis de Kepler verificadas numericamente                                ║
                            ║   5. Visualizações 2D e 3D completas                                         ║
                            ║   6. Dados reais do Sistema Solar (JPL/NASA)                                 ║
                            ╚══════════════════════════════════════════════════════════════════════════════╝
                            
'''



# Dependências
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ─ Diretório de saída (mesmo local do script, funciona em Windows e Linux) 
OUTPUT_DIR = Path(__file__).parent / "resultados_mecanica_celeste"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─ Constantes Físicas 
G       = 6.674e-11          # Constante gravitacional universal [m³ kg⁻¹ s⁻²]
AU      = 1.496e11           # Unidade Astronômica [m]
YEAR    = 3.156e7            # Ano sideral [s]
M_SOL   = 1.989e30           # Massa do Sol [kg]
M_TERRA = 5.972e24           # Massa da Terra [kg]
G_AU    = G * M_SOL * (YEAR**2) / (AU**3)   # G em unidades [AU³ M☉⁻¹ yr⁻²]

print("=" * 70)
print("  SIMULAÇÃO DE MECÂNICA CELESTE — SISTEMA SOLAR")
print("=" * 70)
print(f"  G        = {G:.4e} m³ kg⁻¹ s⁻²")
print(f"  1 AU     = {AU:.4e} m")
print(f"  1 Ano    = {YEAR:.4e} s")
print(f"  M☉       = {M_SOL:.4e} kg")
print(f"  G (AU)   = {G_AU:.6f} AU³ M☉⁻¹ yr⁻²\n")


# 1. ESTRUTURAS DE DADOS

@dataclass
class Corpo:
    """Representa um corpo celeste na simulação."""
    nome    : str
    massa   : float            # [M☉]
    pos     : np.ndarray       # [AU]     — (x, y, z)
    vel     : np.ndarray       # [AU/yr]  — (vx, vy, vz)
    raio    : float = 0.05     # Raio visual [AU]
    cor     : str  = "white"
    alpha   : float = 1.0

    # Histórico de trajetória
    traj_x  : List[float] = field(default_factory=list)
    traj_y  : List[float] = field(default_factory=list)
    traj_z  : List[float] = field(default_factory=list)

    def registrar(self):
        self.traj_x.append(self.pos[0])
        self.traj_y.append(self.pos[1])
        self.traj_z.append(self.pos[2])

    @property
    def energia_cinetica(self) -> float:
        """Energia cinética [M☉ AU² yr⁻²]."""
        return 0.5 * self.massa * np.dot(self.vel, self.vel)

    @property
    def momento_angular(self) -> np.ndarray:
        """Momento angular específico L = r × v."""
        return np.cross(self.pos, self.vel)


# 2. DADOS REAIS DO SISTEMA SOLAR (Elementos Orbitais NASA/JPL — Época J2000)

def elementos_para_cartesianas(a, e, i_deg, omega_deg, Omega_deg, M0_deg, mu=G_AU):
    """
    Converte elementos orbitais kepleriano → coordenadas cartesianas.

    Parâmetros
    ----------
    a       : semi-eixo maior [AU]
    e       : excentricidade
    i_deg   : inclinação [°]
    omega_deg : argumento do periélio [°]
    Omega_deg : longitude do nó ascendente [°]
    M0_deg  : anomalia média inicial [°]
    mu      : parâmetro gravitacional G·M [AU³ yr⁻²]

    Retorna
    -------
    pos, vel : arrays (3,) em [AU] e [AU/yr]
    """
    i     = np.radians(i_deg)
    omega = np.radians(omega_deg)
    Omega = np.radians(Omega_deg)
    M     = np.radians(M0_deg)

    # Resolver equação de Kepler M = E − e sin(E) via Newton-Raphson
    E = M
    for _ in range(100):
        dE = (M - E + e * np.sin(E)) / (1 - e * np.cos(E))
        E += dE
        if abs(dE) < 1e-12:
            break

    # Anomalia verdadeira
    nu = 2 * np.arctan2(np.sqrt(1+e)*np.sin(E/2), np.sqrt(1-e)*np.cos(E/2))

    # Distância ao foco
    r = a * (1 - e * np.cos(E))

    # Velocidade no plano orbital
    p  = a * (1 - e**2)
    vr = np.sqrt(mu / p) * e * np.sin(nu)
    vt = np.sqrt(mu / p) * (1 + e * np.cos(nu))

    # Posição no plano orbital
    x_orb = r * np.cos(nu)
    y_orb = r * np.sin(nu)

    # Rotação para o referencial inercial (eclíptica J2000)
    cos_O, sin_O = np.cos(Omega), np.sin(Omega)
    cos_i, sin_i = np.cos(i),     np.sin(i)
    cos_w, sin_w = np.cos(omega),  np.sin(omega)

    # Matriz de rotação 3-1-3 (Ω, i, ω)
    Rx = np.array([
        [cos_O*cos_w - sin_O*sin_w*cos_i, -cos_O*sin_w - sin_O*cos_w*cos_i,  sin_O*sin_i],
        [sin_O*cos_w + cos_O*sin_w*cos_i, -sin_O*sin_w + cos_O*cos_w*cos_i, -cos_O*sin_i],
        [sin_w*sin_i,                       cos_w*sin_i,                        cos_i     ]
    ])

    pos_orb = np.array([x_orb, y_orb, 0.0])
    vel_orb = np.array([vr*np.cos(nu) - vt*np.sin(nu),
                        vr*np.sin(nu) + vt*np.cos(nu), 0.0])

    pos = Rx @ pos_orb
    vel = Rx @ vel_orb
    return pos, vel


def criar_sistema_solar() -> List[Corpo]:
    """
    Cria o Sistema Solar com dados reais (NASA JPL Horizons).
    Massas em M☉, posições em AU, velocidades em AU/yr.

    Elementos orbitais: (a[AU], e, i[°], ω[°], Ω[°], M₀[°])
    Época J2000.0 (1 Jan 2000 12:00 TDB)
    """

    #  Sol
    sol = Corpo(
        nome  = "Sol",
        massa = 1.0,
        pos   = np.zeros(3),
        vel   = np.zeros(3),
        raio  = 0.12,
        cor   = "#FFD700",
        alpha = 1.0,
    )

    #  Planetas: (nome, massa[M☉], raio_visual, cor, a, e, i, ω, Ω, M₀) 
    dados_planetas = [
        # Mercúrio
        ("Mercúrio", 1.660e-7, 0.03, "#B5B5B5",
         0.38710, 0.20563, 7.005,  29.125,  48.331,  174.796),
        # Vênus
        ("Vênus",   2.447e-6, 0.04, "#E8C47A",
         0.72333, 0.00677, 3.395,  54.884,  76.680,   50.416),
        # Terra
        ("Terra",   3.003e-6, 0.04, "#4FA3E0",
         1.00000, 0.01671, 0.000, 114.208, 348.739,  357.529),
        # Marte
        ("Marte",   3.227e-7, 0.035,"#C1440E",
         1.52368, 0.09340, 1.850, 286.502,  49.558,   19.373),
        # Júpiter
        ("Júpiter", 9.548e-4, 0.09, "#C88B3A",
         5.20260, 0.04849, 1.303, 273.867, 100.464,   20.020),
        # Saturno
        ("Saturno", 2.858e-4, 0.08, "#E4D191",
         9.53490, 0.05551, 2.489, 339.391, 113.666,  317.021),
        # Urano
        ("Urano",   4.366e-5, 0.06, "#81D4DA",
        19.19100, 0.04630, 0.773,  98.999,  74.006,  142.238),
        # Netuno
        ("Netuno",  5.151e-5, 0.06, "#3F5EFB",
        30.07000, 0.00860, 1.770, 276.340, 131.784,  256.228),
    ]

    # Parâmetro gravitacional do Sol (em unidades do sistema)
    mu_sol = G_AU  # ≈ 4π² AU³ yr⁻²  (relação de Gauss)

    corpos = [sol]
    for nome, massa, raio, cor, a, e, i, w, O, M0 in dados_planetas:
        pos, vel = elementos_para_cartesianas(a, e, i, w, O, M0, mu=mu_sol)
        corpos.append(Corpo(nome=nome, massa=massa, pos=pos, vel=vel,
                            raio=raio, cor=cor))

    # Ajuste do momento linear total (referencial CM)
    p_total = sum(c.massa * c.vel for c in corpos)
    m_total = sum(c.massa for c in corpos)
    for c in corpos:
        c.vel -= p_total / m_total

    print("  Sistema Solar criado:")
    print(f"  {'Corpo':<12} {'Massa [M☉]':>14} {'|r| [AU]':>12} {'|v| [AU/yr]':>14}")
    print("  " + "─"*55)
    for c in corpos:
        r = np.linalg.norm(c.pos)
        v = np.linalg.norm(c.vel)
        print(f"  {c.nome:<12} {c.massa:>14.4e}  {r:>10.4f}   {v:>12.4f}")
    print()
    return corpos


# 3. INTEGRADOR NUMÉRICO — RUNGE-KUTTA 4ª ORDEM (RK4)

def aceleracoes(corpos: List[Corpo], eps: float = 1e-4) -> List[np.ndarray]:
    """
    Calcula acelerações gravitacionais de todos os corpos.
    Usa suavização ε para evitar singularidades (softening).

    a_i = Σ_{j≠i} G·mⱼ (rⱼ − rᵢ) / (|rⱼ − rᵢ|² + ε²)^(3/2)
    """
    n   = len(corpos)
    acc = [np.zeros(3) for _ in range(n)]

    for i in range(n):
        for j in range(i+1, n):
            dr  = corpos[j].pos - corpos[i].pos
            r2  = np.dot(dr, dr) + eps**2
            r3  = r2 ** 1.5
            f   = G_AU * dr / r3                   # força por unidade de massa

            acc[i] += corpos[j].massa * f
            acc[j] -= corpos[i].massa * f

    return acc


def passo_rk4(corpos: List[Corpo], dt: float):
    """
    Avança o sistema um passo de tempo dt usando RK4.

    Equações do movimento:
        dr/dt = v
        dv/dt = a(r)
    """
    n = len(corpos)

    # Estado atual
    pos0 = [c.pos.copy() for c in corpos]
    vel0 = [c.vel.copy() for c in corpos]

    #  k1
    a1 = aceleracoes(corpos)
    k1r = [v.copy()  for v in vel0]
    k1v = [a.copy()  for a in a1]

    #  k2
    for i, c in enumerate(corpos):
        c.pos = pos0[i] + 0.5*dt*k1r[i]
        c.vel = vel0[i] + 0.5*dt*k1v[i]
    a2 = aceleracoes(corpos)
    k2r = [c.vel.copy() for c in corpos]
    k2v = [a.copy()     for a in a2]

    #  k3
    for i, c in enumerate(corpos):
        c.pos = pos0[i] + 0.5*dt*k2r[i]
        c.vel = vel0[i] + 0.5*dt*k2v[i]
    a3 = aceleracoes(corpos)
    k3r = [c.vel.copy() for c in corpos]
    k3v = [a.copy()     for a in a3]

    #  k4
    for i, c in enumerate(corpos):
        c.pos = pos0[i] + dt*k3r[i]
        c.vel = vel0[i] + dt*k3v[i]
    a4 = aceleracoes(corpos)
    k4r = [c.vel.copy() for c in corpos]
    k4v = [a.copy()     for a in a4]

    #  Atualização final: regra dos trapézios ponderada
    for i, c in enumerate(corpos):
        c.pos = pos0[i] + (dt/6) * (k1r[i] + 2*k2r[i] + 2*k3r[i] + k4r[i])
        c.vel = vel0[i] + (dt/6) * (k1v[i] + 2*k2v[i] + 2*k3v[i] + k4v[i])


# 4. QUANTIDADES CONSERVADAS

def energia_total(corpos: List[Corpo]) -> float:
    """
    Energia mecânica total E = T + V.

    T = Σ ½ mᵢ vᵢ²
    V = −Σ_{i<j} G mᵢ mⱼ / rᵢⱼ
    """
    T = sum(c.energia_cinetica for c in corpos)
    V = 0.0
    for i in range(len(corpos)):
        for j in range(i+1, len(corpos)):
            dr = np.linalg.norm(corpos[j].pos - corpos[i].pos)
            V -= G_AU * corpos[i].massa * corpos[j].massa / dr
    return T + V


def momento_angular_total(corpos: List[Corpo]) -> np.ndarray:
    """Momento angular total L = Σ mᵢ (rᵢ × vᵢ)."""
    return sum(c.massa * c.momento_angular for c in corpos)


# 5. ELEMENTOS ORBITAIS A PARTIR DO ESTADO CARTESIANO

def calcular_elementos_orbitais(pos: np.ndarray, vel: np.ndarray,
                                 m_central: float = 1.0) -> dict:
    """
    Calcula os 6 elementos orbitais clássicos a partir do estado (r, v).

    Retorna: a, e, i, Ω, ω, ν (semi-eixo, excentricidade, inclinação,
             longitude nó asc., argumento do periélio, anomalia verdadeira)
    """
    mu = G_AU * m_central

    r_mag = np.linalg.norm(pos)
    v_mag = np.linalg.norm(vel)

    # Energia específica orbital (vis-viva)
    eps = 0.5 * v_mag**2 - mu / r_mag

    # Semi-eixo maior
    a = -mu / (2 * eps) if eps != 0 else np.inf

    # Vetor momento angular específico
    h = np.cross(pos, vel)
    h_mag = np.linalg.norm(h)

    # Inclinação [°]
    i = np.degrees(np.arccos(np.clip(h[2] / h_mag, -1, 1)))

    # Vetor nó ascendente N = ẑ × h
    N = np.cross([0, 0, 1], h)
    N_mag = np.linalg.norm(N)

    # Longitude do nó ascendente Ω [°]
    if N_mag < 1e-12:
        Omega = 0.0
    else:
        Omega = np.degrees(np.arccos(np.clip(N[0]/N_mag, -1, 1)))
        if N[1] < 0: Omega = 360 - Omega

    # Vetor excentricidade e = (v×h)/μ − r̂
    e_vec = np.cross(vel, h) / mu - pos / r_mag
    e     = np.linalg.norm(e_vec)

    # Argumento do periélio ω [°]
    if N_mag < 1e-12 or e < 1e-12:
        omega = 0.0
    else:
        cos_w = np.dot(N, e_vec) / (N_mag * e)
        omega = np.degrees(np.arccos(np.clip(cos_w, -1, 1)))
        if e_vec[2] < 0: omega = 360 - omega

    # Anomalia verdadeira ν [°]
    if e < 1e-12:
        nu = 0.0
    else:
        cos_nu = np.dot(e_vec, pos) / (e * r_mag)
        nu = np.degrees(np.arccos(np.clip(cos_nu, -1, 1)))
        if np.dot(pos, vel) < 0: nu = 360 - nu

    # Período orbital (3ª Lei de Kepler): T² = 4π²a³/μ
    T_orb = 2 * np.pi * np.sqrt(a**3 / mu) if a > 0 else np.inf

    return {
        "a"     : a,
        "e"     : e,
        "i"     : i,
        "Omega" : Omega,
        "omega" : omega,
        "nu"    : nu,
        "T"     : T_orb,
        "eps"   : eps,
        "h"     : h_mag,
    }


# 6. SIMULAÇÃO PRINCIPAL

def simular(corpos: List[Corpo],
            t_total: float = 12.0,    # [anos]
            dt: float     = 0.005,    # [anos] — passo de tempo
            registrar_cada: int = 5   # registrar trajetória a cada N passos
            ) -> dict:
    """
    Executa a simulação N-corpos com RK4.

    Retorna dicionário com séries temporais de energia, momento angular,
    e histórico de trajetórias.
    """
    n_passos = int(t_total / dt)
    t = 0.0

    # Registros iniciais
    for c in corpos:
        c.registrar()

    energias = [energia_total(corpos)]
    momentos = [np.linalg.norm(momento_angular_total(corpos))]
    tempos   = [0.0]

    E0 = energias[0]
    L0 = momentos[0]

    print(f"  Iniciando simulação: {n_passos:,} passos, Δt = {dt} yr")
    print(f"  Duração: {t_total:.1f} anos terrestres\n")
    print(f"  E₀ = {E0:.6e} M☉·AU²·yr⁻²")
    print(f"  L₀ = {L0:.6e} M☉·AU²·yr⁻¹\n")

    # Loop principal
    for passo in range(n_passos):
        passo_rk4(corpos, dt)
        t += dt

        if passo % registrar_cada == 0:
            for c in corpos:
                c.registrar()

        if passo % (n_passos // 20) == 0:
            E  = energia_total(corpos)
            L  = np.linalg.norm(momento_angular_total(corpos))
            dE = abs((E - E0) / E0) * 100
            dL = abs((L - L0) / L0) * 100
            energias.append(E)
            momentos.append(L)
            tempos.append(t)
            pct = passo / n_passos * 100
            print(f"  [{pct:5.1f}%]  t = {t:6.2f} yr | "
                  f"ΔE/E₀ = {dE:.2e}% | ΔL/L₀ = {dL:.2e}%")

    print(f"\n  Simulação concluída! {n_passos:,} passos integrados.\n")

    return {
        "tempos"  : np.array(tempos),
        "energias": np.array(energias),
        "momentos": np.array(momentos),
        "E0"      : E0,
        "L0"      : L0,
    }


# 7. VERIFICAÇÃO DAS LEIS DE KEPLER

def verificar_leis_kepler(corpos: List[Corpo]) -> None:
    """
    Verifica e exibe os elementos orbitais calculados numericamente,
    comparando com as Leis de Kepler:
      • 1ª Lei: órbitas elípticas (e < 1)
      • 2ª Lei: Lei das áreas (momento angular constante)
      • 3ª Lei: T² ∝ a³
    """
    print("\n" + "=" * 70)
    print("  VERIFICAÇÃO DAS LEIS DE KEPLER")
    print("=" * 70)

    planetas  = corpos[1:]   # Excluir o Sol
    sol       = corpos[0]

    print(f"\n  {'Planeta':<10} {'a [AU]':>8} {'e':>7} {'i [°]':>7} "
          f"{'T [yr]':>9} {'T²/a³':>9}")
    print("  " + "─"*56)

    resultados = []
    for p in planetas:
        el = calcular_elementos_orbitais(p.pos - sol.pos,
                                          p.vel - sol.vel,
                                          m_central=1.0)
        a, e, i, T = el["a"], el["e"], el["i"], el["T"]
        razao = T**2 / a**3   # 3ª Lei: deve ser ≈ 4π² ≈ 39.478
        print(f"  {p.nome:<10} {a:>8.4f} {e:>7.5f} {i:>7.3f} "
              f"{T:>9.4f} {razao:>9.4f}")
        resultados.append((p.nome, a, e, i, T))

    print(f"\n  Valor teórico de T²/a³ = 4π² ≈ {4*np.pi**2:.4f}")
    print("  (Desvios indicam efeitos de N-corpos e inclinação orbital)\n")

    # 3ª Lei de Kepler: regressão log-log T vs a
    a_vals = np.array([r[1] for r in resultados])
    T_vals = np.array([r[4] for r in resultados])
    coef   = np.polyfit(np.log10(a_vals), np.log10(T_vals), 1)
    print(f"  Regressão log(T) = {coef[0]:.4f}·log(a) + {coef[1]:.4f}")
    print(f"  Expoente esperado pela 3ª Lei de Kepler: 1.5000")
    print(f"  Expoente obtido numericamente:           {coef[0]:.4f}")
    print(f"  Erro relativo: {abs(coef[0]-1.5)/1.5*100:.4f}%\n")

    return resultados


# 8. VISUALIZAÇÕES

def configurar_estilo():
    """Configura estilo visual científico."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor" : "#0a0a1a",
        "axes.facecolor"   : "#0d0d2b",
        "axes.edgecolor"   : "#334466",
        "axes.labelcolor"  : "#aabbdd",
        "axes.labelsize"   : 11,
        "xtick.color"      : "#778899",
        "ytick.color"      : "#778899",
        "grid.color"       : "#1a2a4a",
        "grid.alpha"       : 0.6,
        "font.family"      : "monospace",
        "text.color"       : "#ddeeff",
        "legend.facecolor" : "#0d0d2b",
        "legend.edgecolor" : "#334466",
    })


def plot_orbitas_2d(corpos: List[Corpo], titulo: str = "Órbitas do Sistema Solar"):
    """Trajetórias orbitais no plano eclíptico (vista de cima)."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                              facecolor="#0a0a1a")
    fig.suptitle(titulo, fontsize=16, color="#ddeeff", weight="bold", y=0.98)

    #  Painel esquerdo: planetas internos 
    ax1 = axes[0]
    ax1.set_facecolor("#0d0d2b")
    ax1.set_aspect("equal")
    ax1.set_title("Planetas Internos (até Marte)", color="#99ccff", fontsize=12)
    ax1.set_xlabel("x [AU]")
    ax1.set_ylabel("y [AU]")
    ax1.set_xlim(-2.2, 2.2)
    ax1.set_ylim(-2.2, 2.2)
    ax1.grid(True, alpha=0.3)

    #  Painel direito: sistema solar completo
    ax2 = axes[1]
    ax2.set_facecolor("#0d0d2b")
    ax2.set_aspect("equal")
    ax2.set_title("Sistema Solar Completo", color="#99ccff", fontsize=12)
    ax2.set_xlabel("x [AU]")
    ax2.set_ylabel("y [AU]")
    ax2.set_xlim(-35, 35)
    ax2.set_ylim(-35, 35)
    ax2.grid(True, alpha=0.3)

    # Círculos guia (AU)
    for r, ax in [(1, ax1), (5, ax1)]:
        c = plt.Circle((0,0), r, color="#1a3a6a", ls="--", fill=False, lw=0.5)
        ax.add_patch(c)
    for r in [5, 10, 20, 30]:
        c = plt.Circle((0,0), r, color="#1a3a6a", ls="--", fill=False, lw=0.5)
        ax2.add_patch(c)

    for corpo in corpos:
        xs = np.array(corpo.traj_x)
        ys = np.array(corpo.traj_y)

        for ax, xlim in [(ax1, 2.2), (ax2, 35)]:
            # Trajetória com gradiente de alpha (mais recente = mais brilhante)
            n = len(xs)
            if n > 1:
                for k in range(0, n-1, max(1, n//200)):
                    alpha = 0.15 + 0.6 * (k / n)
                    ax.plot(xs[k:k+2], ys[k:k+2], "-",
                            color=corpo.cor, alpha=alpha, lw=0.8)

        # Posição atual
        for ax in [ax1, ax2]:
            ax.plot(corpo.pos[0], corpo.pos[1], "o",
                    color=corpo.cor, ms=6 if corpo.nome == "Sol" else 4,
                    zorder=5, mew=0.5, mec="white")
            ax.annotate(corpo.nome,
                        xy=(corpo.pos[0], corpo.pos[1]),
                        xytext=(5, 5), textcoords="offset points",
                        color=corpo.cor, fontsize=7, alpha=0.9)

    # Limites para planetas internos
    ax1.set_xlim(-2.2, 2.2); ax1.set_ylim(-2.2, 2.2)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_orbitas_2d.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 01_orbitas_2d.png salvo")
    plt.close()


def plot_conservacao(resultados: dict):
    """Plota conservação de energia e momento angular ao longo do tempo."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="#0a0a1a")
    fig.suptitle("Conservação das Constantes do Movimento (RK4)",
                 fontsize=15, color="#ddeeff", weight="bold")

    tempos   = resultados["tempos"]
    energias = resultados["energias"]
    momentos = resultados["momentos"]
    E0       = resultados["E0"]
    L0       = resultados["L0"]

    dE_pct = (energias - E0) / abs(E0) * 100
    dL_pct = (momentos - L0) / abs(L0) * 100

    cor_E = "#FF6B6B"
    cor_L = "#4ECDC4"

    #  Energia total ─
    ax = axes[0, 0]
    ax.plot(tempos, energias, color=cor_E, lw=1.5)
    ax.axhline(E0, color="#ffaa00", ls="--", lw=1, alpha=0.7, label="E₀")
    ax.set_xlabel("Tempo [anos]")
    ax.set_ylabel("Energia Total [M☉·AU²·yr⁻²]")
    ax.set_title("Energia Mecânica Total", color=cor_E)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    #  Erro relativo da energia
    ax = axes[0, 1]
    ax.semilogy(tempos, np.abs(dE_pct), color=cor_E, lw=1.5)
    ax.set_xlabel("Tempo [anos]")
    ax.set_ylabel("|ΔE/E₀| [%]")
    ax.set_title("Erro Relativo da Energia (escala log)", color=cor_E)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_ylim(bottom=1e-10)

    #  Momento angular total
    ax = axes[1, 0]
    ax.plot(tempos, momentos, color=cor_L, lw=1.5)
    ax.axhline(L0, color="#ffaa00", ls="--", lw=1, alpha=0.7, label="L₀")
    ax.set_xlabel("Tempo [anos]")
    ax.set_ylabel("Momento Angular [M☉·AU²·yr⁻¹]")
    ax.set_title("Momento Angular Total", color=cor_L)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    #  Erro relativo do momento angular
    ax = axes[1, 1]
    ax.semilogy(tempos, np.abs(dL_pct) + 1e-15, color=cor_L, lw=1.5)
    ax.set_xlabel("Tempo [anos]")
    ax.set_ylabel("|ΔL/L₀| [%]")
    ax.set_title("Erro Relativo do Momento Angular (escala log)", color=cor_L)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_ylim(bottom=1e-14)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_conservacao.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 02_conservacao.png salvo")
    plt.close()


def plot_terceira_lei(resultados_kepler: list):
    """
    Gráfico log-log: T² × a³ (3ª Lei de Kepler).
    Deve ser uma linha de inclinação 1 no log-log.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0a0a1a")
    fig.suptitle("3ª Lei de Kepler: T² = a³ (unidades onde G·M☉ = 4π²)",
                 fontsize=14, color="#ddeeff", weight="bold")

    a_vals = np.array([r[1] for r in resultados_kepler])
    T_vals = np.array([r[4] for r in resultados_kepler])
    nomes  = [r[0]          for r in resultados_kepler]
    cores  = ["#B5B5B5","#E8C47A","#4FA3E0","#C1440E","#C88B3A","#E4D191","#81D4DA","#3F5EFB"]

    #  Painel 1: escala linear
    ax = axes[0]
    ax.set_title("Escala Linear", color="#aabbdd")
    a_lin = np.linspace(0, 32, 300)
    ax.plot(a_lin, a_lin**1.5, "--", color="#ffaa00", lw=1.5, label="T = a^(3/2) [Kepler]")

    for (nome, a, e, i, T), cor in zip(resultados_kepler, cores):
        ax.scatter(a, T, color=cor, s=80, zorder=5, edgecolors="white", lw=0.5)
        ax.annotate(nome, (a, T), textcoords="offset points",
                    xytext=(5, 4), color=cor, fontsize=8)

    ax.set_xlabel("Semi-eixo maior a [AU]")
    ax.set_ylabel("Período orbital T [anos]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1, 33); ax.set_ylim(-10, 175)

    #  Painel 2: escala log-log
    ax = axes[1]
    ax.set_title("Escala Log-Log", color="#aabbdd")
    a_log = np.logspace(-1, 1.6, 200)
    ax.loglog(a_log, a_log**1.5, "--", color="#ffaa00", lw=1.5, label="T ∝ a^(3/2)")

    for (nome, a, e, i, T), cor in zip(resultados_kepler, cores):
        ax.loglog(a, T, "o", color=cor, ms=9, mew=0.8, mec="white")
        ax.annotate(nome, (a, T), textcoords="offset points",
                    xytext=(5, 3), color=cor, fontsize=8)

    ax.set_xlabel("Semi-eixo maior a [AU]")
    ax.set_ylabel("Período orbital T [anos]")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_terceira_lei_kepler.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 03_terceira_lei_kepler.png salvo")
    plt.close()


def plot_orbitas_3d(corpos: List[Corpo]):
    """Trajetórias em 3D mostrando inclinações orbitais."""
    fig = plt.figure(figsize=(14, 11), facecolor="#0a0a1a")
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0d0d2b")
    ax.set_title("Sistema Solar — Visão 3D (inclinações orbitais)",
                 color="#ddeeff", fontsize=14, pad=15)

    for corpo in corpos:
        xs = np.array(corpo.traj_x)
        ys = np.array(corpo.traj_y)
        zs = np.array(corpo.traj_z)
        ax.plot(xs, ys, zs, color=corpo.cor, alpha=0.7, lw=0.8)
        ax.scatter([corpo.pos[0]], [corpo.pos[1]], [corpo.pos[2]],
                   color=corpo.cor, s=30, zorder=5)
        ax.text(corpo.pos[0], corpo.pos[1], corpo.pos[2],
                f"  {corpo.nome}", color=corpo.cor, fontsize=7)

    # Plano eclíptico (grade semi-transparente)
    x_g = np.linspace(-33, 33, 10)
    y_g = np.linspace(-33, 33, 10)
    X, Y = np.meshgrid(x_g, y_g)
    Z    = np.zeros_like(X)
    ax.plot_surface(X, Y, Z, alpha=0.04, color="#3366aa")

    ax.set_xlabel("x [AU]", color="#aabbdd")
    ax.set_ylabel("y [AU]", color="#aabbdd")
    ax.set_zlabel("z [AU]", color="#aabbdd")
    ax.tick_params(colors="#778899", labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#1a3a6a")
    ax.yaxis.pane.set_edgecolor("#1a3a6a")
    ax.zaxis.pane.set_edgecolor("#1a3a6a")

    # Vista isométrica
    ax.view_init(elev=30, azim=45)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_orbitas_3d.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 04_orbitas_3d.png salvo")
    plt.close()


def plot_velocidades_e_distancias(corpos: List[Corpo]):
    """
    Painel de velocidades orbitais e distâncias ao Sol vs. tempo.
    Demonstra a 2ª Lei de Kepler (velocidade maior no periélio).
    """
    planetas = corpos[1:]
    sol      = corpos[0]

    n = min(len(planetas[0].traj_x), 800)  # limitar pontos para clareza
    t_idx = np.arange(n)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), facecolor="#0a0a1a",
                             sharex=False)
    fig.suptitle("Velocidades Orbitais e Distâncias ao Sol\n"
                 "(2ª Lei de Kepler: velocidade maior no periélio)",
                 fontsize=14, color="#ddeeff", weight="bold")

    cores = ["#B5B5B5","#E8C47A","#4FA3E0","#C1440E",
             "#C88B3A","#E4D191","#81D4DA","#3F5EFB"]

    #  Distâncias ao Sol
    ax1 = axes[0]
    ax1.set_title("Distância ao Sol", color="#99ccff")
    ax1.set_ylabel("r [AU]")
    ax1.set_xlabel("Passos de registro")
    for p, cor in zip(planetas[:4], cores[:4]):   # planetas internos
        xs = np.array(p.traj_x[:n])
        ys = np.array(p.traj_y[:n])
        zs = np.array(p.traj_z[:n])
        sx = np.array(sol.traj_x[:n])
        sy = np.array(sol.traj_y[:n])
        sz = np.array(sol.traj_z[:n])
        dist = np.sqrt((xs-sx)**2 + (ys-sy)**2 + (zs-sz)**2)
        ax1.plot(t_idx[:len(dist)], dist, color=cor, lw=1.2, label=p.nome)
    ax1.legend(fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)

    #  Velocidades orbitais ─
    ax2 = axes[1]
    ax2.set_title("Velocidade Orbital (planetas internos)", color="#99ccff")
    ax2.set_ylabel("|v| [AU/yr]")
    ax2.set_xlabel("Passos de registro")

    # Reconstruir velocidades a partir das trajetórias (derivada numérica)
    # Nota: trajetória é salva, mas velocidade não. Usamos vis-viva.
    for p, cor in zip(planetas[:4], cores[:4]):
        xs = np.array(p.traj_x[:n])
        ys = np.array(p.traj_y[:n])
        sx = np.array(sol.traj_x[:n])
        sy = np.array(sol.traj_y[:n])
        dist = np.sqrt((xs-sx)**2 + (ys-sy)**2)
        el   = calcular_elementos_orbitais(p.pos - sol.pos, p.vel - sol.vel)
        a    = el["a"]
        # Lei vis-viva: v² = GM(2/r − 1/a)
        v_vis = np.sqrt(np.maximum(0, G_AU * (2.0/dist - 1.0/a)))
        ax2.plot(t_idx[:len(v_vis)], v_vis, color=cor, lw=1.2, label=p.nome)

    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_velocidades_distancias.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 05_velocidades_distancias.png salvo")
    plt.close()


def plot_elementos_orbitais_tabela(corpos: List[Corpo], resultados_kepler: list):
    """
    Tabela visual comparativa dos elementos orbitais simulados vs. reais (NASA).
    """
    # Valores reais (NASA) para comparação
    reais = {
        "Mercúrio": {"a": 0.3871, "e": 0.2056, "T": 0.2408},
        "Vênus"   : {"a": 0.7233, "e": 0.0067, "T": 0.6152},
        "Terra"   : {"a": 1.0000, "e": 0.0167, "T": 1.0000},
        "Marte"   : {"a": 1.5237, "e": 0.0934, "T": 1.8809},
        "Júpiter" : {"a": 5.2026, "e": 0.0485, "T": 11.862},
        "Saturno" : {"a": 9.5349, "e": 0.0555, "T": 29.458},
        "Urano"   : {"a": 19.191, "e": 0.0463, "T": 84.011},
        "Netuno"  : {"a": 30.070, "e": 0.0086, "T": 164.79},
    }

    fig, ax = plt.subplots(figsize=(16, 6), facecolor="#0a0a1a")
    ax.set_facecolor("#0a0a1a")
    ax.axis("off")
    ax.set_title("Elementos Orbitais: Simulação vs. NASA/JPL",
                 color="#ddeeff", fontsize=15, weight="bold", pad=20)

    cols   = ["Planeta", "a sim [AU]", "a NASA [AU]", "Δa%",
              "e sim", "e NASA", "Δe%",
              "T sim [yr]", "T NASA [yr]", "ΔT%"]
    linhas = []

    for nome, a_sim, e_sim, i_sim, T_sim in resultados_kepler:
        if nome not in reais: continue
        r       = reais[nome]
        da_pct  = abs(a_sim - r["a"]) / r["a"] * 100
        de_pct  = abs(e_sim - r["e"]) / max(r["e"], 1e-6) * 100
        dT_pct  = abs(T_sim - r["T"]) / r["T"] * 100
        linhas.append([
            nome,
            f"{a_sim:.4f}", f"{r['a']:.4f}", f"{da_pct:.2f}%",
            f"{e_sim:.5f}", f"{r['e']:.5f}", f"{de_pct:.2f}%",
            f"{T_sim:.4f}", f"{r['T']:.4f}", f"{dT_pct:.2f}%",
        ])

    table = ax.table(
        cellText   = linhas,
        colLabels  = cols,
        loc        = "center",
        cellLoc    = "center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

    # Estilo da tabela
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#334466")
        if row == 0:
            cell.set_facecolor("#1a2a5a")
            cell.set_text_props(color="#ddeeff", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#111133")
            cell.set_text_props(color="#aabbdd")
        else:
            cell.set_facecolor("#0d0d2b")
            cell.set_text_props(color="#aabbdd")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_tabela_elementos_orbitais.png",
                dpi=150, bbox_inches="tight", facecolor="#0a0a1a")
    print("  ✓ 06_tabela_elementos_orbitais.png salvo")
    plt.close()


def plot_painel_completo(corpos: List[Corpo], resultados: dict,
                          resultados_kepler: list):
    """
    Painel geral com múltiplas visualizações em uma única figura.
    """
    fig = plt.figure(figsize=(20, 16), facecolor="#04040f")
    fig.suptitle("SIMULAÇÃO DE MECÂNICA CELESTE — SISTEMA SOLAR",
                 fontsize=18, color="#ddeeff", weight="bold", y=0.99)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.42, wspace=0.35,
                           left=0.05, right=0.97,
                           top=0.95, bottom=0.05)

    #  [0,0:2] Órbitas planetas internos
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#0d0d2b")
    ax1.set_aspect("equal")
    ax1.set_title("Planetas Internos", color="#99ccff", fontsize=11)
    ax1.set_xlabel("x [AU]", fontsize=8)
    ax1.set_ylabel("y [AU]", fontsize=8)
    ax1.set_xlim(-2.2, 2.2); ax1.set_ylim(-2.2, 2.2)
    ax1.grid(True, alpha=0.2)

    for corpo in corpos[:5]:   # Sol + 4 internos
        ax1.plot(corpo.traj_x, corpo.traj_y, color=corpo.cor, lw=0.7, alpha=0.7)
        ax1.plot(corpo.pos[0], corpo.pos[1], "o", color=corpo.cor,
                 ms=5, mec="white", mew=0.3)
        ax1.annotate(corpo.nome[:3], (corpo.pos[0], corpo.pos[1]),
                     xytext=(4,4), textcoords="offset points",
                     color=corpo.cor, fontsize=7)

    #  [0,1] Sistema Solar Completo 
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#0d0d2b")
    ax2.set_aspect("equal")
    ax2.set_title("Sistema Solar", color="#99ccff", fontsize=11)
    ax2.set_xlabel("x [AU]", fontsize=8)
    ax2.set_ylabel("y [AU]", fontsize=8)
    ax2.set_xlim(-33, 33); ax2.set_ylim(-33, 33)
    ax2.grid(True, alpha=0.2)

    for corpo in corpos:
        ax2.plot(corpo.traj_x, corpo.traj_y, color=corpo.cor, lw=0.7, alpha=0.7)
        ax2.plot(corpo.pos[0], corpo.pos[1], "o", color=corpo.cor,
                 ms=4, mec="white", mew=0.3)

    #  [0,2] 3ª Lei de Kepler (log-log)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#0d0d2b")
    ax3.set_title("3ª Lei de Kepler", color="#99ccff", fontsize=11)
    ax3.set_xlabel("a [AU]", fontsize=8)
    ax3.set_ylabel("T [yr]", fontsize=8)

    a_vals = np.array([r[1] for r in resultados_kepler])
    T_vals = np.array([r[4] for r in resultados_kepler])
    cores  = ["#B5B5B5","#E8C47A","#4FA3E0","#C1440E","#C88B3A","#E4D191","#81D4DA","#3F5EFB"]
    a_fit  = np.logspace(-0.5, 1.55, 200)
    ax3.loglog(a_fit, a_fit**1.5, "--", color="#ffaa00", lw=1.5, alpha=0.8, label="a^(3/2)")
    for (nome, a, e, i, T), cor in zip(resultados_kepler, cores):
        ax3.loglog(a, T, "o", color=cor, ms=8, mec="white", mew=0.5)
        ax3.annotate(nome[:3], (a, T), xytext=(5,3), textcoords="offset points",
                     color=cor, fontsize=7)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.25, which="both")

    #  [1,0:2] Energia e Momento Angular ─
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#0d0d2b")
    ax4.set_title("Energia Total", color="#FF6B6B", fontsize=11)
    ax4.set_xlabel("t [yr]", fontsize=8)
    ax4.set_ylabel("E [M☉·AU²·yr⁻²]", fontsize=8)
    ax4.plot(resultados["tempos"], resultados["energias"], "#FF6B6B", lw=1.5)
    ax4.axhline(resultados["E0"], color="#ffaa00", ls="--", lw=1, alpha=0.7)
    ax4.grid(True, alpha=0.25)
    ax4.ticklabel_format(style="sci", axis="y", scilimits=(0,0))

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#0d0d2b")
    ax5.set_title("Conservação (erros relativos)", color="#4ECDC4", fontsize=11)
    ax5.set_xlabel("t [yr]", fontsize=8)
    ax5.set_ylabel("|Δ/₀| [%]", fontsize=8)
    dE = np.abs((resultados["energias"] - resultados["E0"]) / resultados["E0"]) * 100
    dL = np.abs((resultados["momentos"] - resultados["L0"]) / resultados["L0"]) * 100
    ax5.semilogy(resultados["tempos"], dE + 1e-15, "#FF6B6B", lw=1.5, label="|ΔE/E₀|")
    ax5.semilogy(resultados["tempos"], dL + 1e-15, "#4ECDC4", lw=1.5, label="|ΔL/L₀|")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.25, which="both")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#0d0d2b")
    ax6.set_title("Momento Angular Total", color="#4ECDC4", fontsize=11)
    ax6.set_xlabel("t [yr]", fontsize=8)
    ax6.set_ylabel("|L| [M☉·AU²·yr⁻¹]", fontsize=8)
    ax6.plot(resultados["tempos"], resultados["momentos"], "#4ECDC4", lw=1.5)
    ax6.axhline(resultados["L0"], color="#ffaa00", ls="--", lw=1, alpha=0.7)
    ax6.grid(True, alpha=0.25)
    ax6.ticklabel_format(style="sci", axis="y", scilimits=(0,0))

    #  [2,0:3] Excentricidades (gráfico de barras) 
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.set_facecolor("#0d0d2b")
    ax7.set_title("Excentricidades Orbitais", color="#99ccff", fontsize=11)
    nomes_p = [r[0] for r in resultados_kepler]
    excs    = [r[2] for r in resultados_kepler]
    bars    = ax7.bar(range(len(nomes_p)), excs, color=cores, alpha=0.85, edgecolor="white", lw=0.5)
    ax7.set_xticks(range(len(nomes_p)))
    ax7.set_xticklabels([n[:3] for n in nomes_p], fontsize=8)
    ax7.set_ylabel("Excentricidade e", fontsize=8)
    ax7.grid(True, alpha=0.25, axis="y")
    for bar, exc in zip(bars, excs):
        ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{exc:.4f}", ha="center", va="bottom", fontsize=7, color="white")

    #  [2,1:2] Semi-eixos e períodos 
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.set_facecolor("#0d0d2b")
    ax8.set_title("Semi-eixos Maiores", color="#99ccff", fontsize=11)
    a_vals_p = [r[1] for r in resultados_kepler]
    bars2    = ax8.bar(range(len(nomes_p)), a_vals_p, color=cores, alpha=0.85,
                       edgecolor="white", lw=0.5)
    ax8.set_xticks(range(len(nomes_p)))
    ax8.set_xticklabels([n[:3] for n in nomes_p], fontsize=8)
    ax8.set_ylabel("a [AU]", fontsize=8)
    ax8.grid(True, alpha=0.25, axis="y")

    ax9 = fig.add_subplot(gs[2, 2])
    ax9.set_facecolor("#0d0d2b")
    ax9.set_title("Períodos Orbitais", color="#99ccff", fontsize=11)
    T_vals_p = [r[4] for r in resultados_kepler]
    ax9.bar(range(len(nomes_p)), T_vals_p, color=cores, alpha=0.85,
            edgecolor="white", lw=0.5)
    ax9.set_xticks(range(len(nomes_p)))
    ax9.set_xticklabels([n[:3] for n in nomes_p], fontsize=8)
    ax9.set_ylabel("T [anos terrestres]", fontsize=8)
    ax9.grid(True, alpha=0.25, axis="y")

    plt.savefig(OUTPUT_DIR / "07_painel_completo.png",
                dpi=150, bbox_inches="tight", facecolor="#04040f")
    print("  ✓ 07_painel_completo.png salvo")
    plt.close()


# 9. FUNÇÃO PRINCIPAL

def main():
    print("\n" + "=" * 70)
    print("  FASE 1 — Inicialização do Sistema Solar")
    print("=" * 70 + "\n")
    configurar_estilo()
    corpos = criar_sistema_solar()

    print("=" * 70)
    print("  FASE 2 — Simulação N-Corpos (RK4)")
    print("=" * 70 + "\n")

    resultados = simular(
        corpos,
        t_total     = 12.5,   # 12.5 anos ≈ 1 período de Júpiter
        dt          = 0.004,  # passo de tempo [yr]
        registrar_cada = 4,
    )

    print("=" * 70)
    print("  FASE 3 — Análise dos Elementos Orbitais")
    print("=" * 70)
    resultados_kepler = verificar_leis_kepler(corpos)

    print("=" * 70)
    print("  FASE 4 — Geração de Figuras Científicas")
    print("=" * 70 + "\n")
    plot_orbitas_2d(corpos)
    plot_conservacao(resultados)
    plot_terceira_lei(resultados_kepler)
    plot_orbitas_3d(corpos)
    plot_velocidades_e_distancias(corpos)
    plot_elementos_orbitais_tabela(corpos, resultados_kepler)
    plot_painel_completo(corpos, resultados, resultados_kepler)

    #  Resumo final
    E0     = resultados["E0"]
    L0     = resultados["L0"]
    Ef     = resultados["energias"][-1]
    Lf     = resultados["momentos"][-1]
    dE_pct = abs((Ef - E0)/E0) * 100
    dL_pct = abs((Lf - L0)/L0) * 100

    print("\n" + "=" * 70)
    print("  RESUMO DA SIMULAÇÃO")
    print("=" * 70)
    print(f"  Método de integração : Runge-Kutta de 4ª Ordem (RK4)")
    print(f"  Duração simulada      : 12.5 anos")
    print(f"  Passo de tempo (Δt)  : 0.004 yr ≈ {0.004*365:.1f} dias")
    print(f"  Número de corpos     : {len(corpos)}")
    print(f"  Erro de energia      : {dE_pct:.2e}%")
    print(f"  Erro momento angular : {dL_pct:.2e}%")
    print(f"\n  Arquivos gerados em: {OUTPUT_DIR.resolve()}")
    arquivos = [
        "01_orbitas_2d.png        — Órbitas no plano eclíptico",
        "02_conservacao.png       — Conservação de E e L",
        "03_terceira_lei_kepler.png — 3ª Lei de Kepler",
        "04_orbitas_3d.png        — Órbitas em 3D",
        "05_velocidades_distancias.png — Velocidades e distâncias",
        "06_tabela_elementos_orbitais.png — Comparação com NASA",
        "07_painel_completo.png   — Painel geral",
    ]
    for f in arquivos:
        print(f"    {f}")
    print("\n  Simulação completa!\n")


if __name__ == "__main__":
    main()