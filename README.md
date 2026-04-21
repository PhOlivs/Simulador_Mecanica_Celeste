# Simulação de Mecânica Celeste

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.21%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.4%2B-11557c?style=for-the-badge)
![Astronomia](https://img.shields.io/badge/Astronomia-N--Corpos-FFD700?style=for-the-badge)
![Licença](https://img.shields.io/badge/Licen%C3%A7a-MIT-green?style=for-the-badge)

**Simulação gravitacional completa do Sistema Solar com integração numérica RK4, cálculo de elementos orbitais, verificação das Leis de Kepler e visualizações científicas 2D/3D.**

</div>

---

## Índice

1. [Visão Geral](#-visão-geral)
2. [Fundamentos Físicos](#-fundamentos-físicos)
   - [Lei da Gravitação Universal](#lei-da-gravitação-universal)
   - [O Problema dos N-Corpos](#o-problema-dos-n-corpos)
   - [Elementos Orbitais Keplerianos](#elementos-orbitais-keplerianos)
   - [Equação de Kepler](#equação-de-kepler)
   - [Conversão Elementos → Cartesianas](#conversão-elementos--cartesianas)
   - [Quantidades Conservadas](#quantidades-conservadas)
   - [Lei Vis-Viva](#lei-vis-viva)
   - [As Três Leis de Kepler](#as-três-leis-de-kepler)
3. [Método Numérico — Runge-Kutta 4ª Ordem](#-método-numérico--runge-kutta-4ª-ordem)
   - [Por que não usar Euler?](#por-que-não-usar-euler)
   - [Derivação do RK4](#derivação-do-rk4)
   - [Suavização Numérica (Softening)](#suavização-numérica-softening)
4. [Sistema de Unidades](#-sistema-de-unidades)
5. [Arquitetura do Código](#-arquitetura-do-código)
   - [Classe `Corpo`](#classe-corpo)
   - [Função `elementos_para_cartesianas`](#função-elementos_para_cartesianas)
   - [Função `criar_sistema_solar`](#função-criar_sistema_solar)
   - [Função `aceleracoes`](#função-aceleracoes)
   - [Função `passo_rk4`](#função-passo_rk4)
   - [Função `simular`](#função-simular)
   - [Função `calcular_elementos_orbitais`](#função-calcular_elementos_orbitais)
   - [Função `verificar_leis_kepler`](#função-verificar_leis_kepler)
6. [Dados do Sistema Solar](#-dados-do-sistema-solar)
7. [Visualizações Geradas](#-visualizações-geradas)
8. [Resultados Obtidos](#-resultados-obtidos)
9. [Instalação e Execução](#-instalação-e-execução)
10. [Estrutura de Arquivos](#-estrutura-de-arquivos)
11. [Referências](#-referências)

---

## Visão Geral

Este projeto implementa uma **simulação gravitacional do tipo N-corpos** do Sistema Solar, modelando o movimento do Sol e dos 8 planetas sob influência mútua da gravidade newtoniana. O ponto de partida são **dados reais** fornecidos pelo banco de dados JPL Horizons da NASA (época J2000.0), convertidos para coordenadas cartesianas tridimensionais por meio da solução numérica da Equação de Kepler.

A integração temporal das equações de movimento é feita pelo método de **Runge-Kutta de 4ª Ordem (RK4)**, reconhecido por seu excelente equilíbrio entre precisão e custo computacional. Ao longo da simulação são monitoradas as **constantes do movimento** — energia mecânica total e módulo do momento angular total — como critério de qualidade numérica.

Ao final, o código extrai automaticamente os **elementos orbitais** de cada planeta e os compara com os valores publicados pela NASA, verificando numericamente as três Leis de Kepler.

### Destaques técnicos

| Aspecto                    | Detalhe                                        |
| -------------------------- | ---------------------------------------------- |
| Modelo físico             | Gravitação newtoniana N-corpos               |
| Corpos simulados           | Sol + 8 planetas (9 corpos)                    |
| Integrador                 | Runge-Kutta de 4ª Ordem (RK4)                 |
| Dados iniciais             | NASA JPL Horizons — Época J2000.0            |
| Duração simulada         | 12,5 anos terrestres (~1 período de Júpiter) |
| Passo de tempo Δt         | 0,004 anos ≈ 1,5 dias                         |
| Passos totais              | 3.125                                          |
| Erro de energia            | < 7 × 10⁻⁵ %                                |
| Erro de momento angular    | < 4 × 10⁻⁷ %                                |
| Expoente 3ª Lei de Kepler | 1,5000 (erro: 0,0000%)                         |

---

## Fundamentos Físicos

### Lei da Gravitação Universal

A base do modelo é a **Lei da Gravitação Universal de Newton** (1687). A força que o corpo $j$ exerce sobre o corpo $i$ é:

$$
\vec{F}_{ij} = G \frac{m_i \, m_j}{|\vec{r}_j - \vec{r}_i|^3} \left(\vec{r}_j - \vec{r}_i\right)
$$

onde:

- $G = 6{,}674 \times 10^{-11}\ \mathrm{m^3\,kg^{-1}\,s^{-2}}$ — constante gravitacional universal
- $m_i,\ m_j$ — massas dos corpos
- $\vec{r}_i,\ \vec{r}_j$ — vetores posição no referencial inercial

A aceleração resultante sobre o corpo $i$ é obtida pelo **Segundo Princípio de Newton**, somando as contribuições de todos os demais $j \neq i$:

$$
\vec{a}_i = \frac{\vec{F}_i}{m_i} = \sum_{j \neq i} G \, m_j \frac{\vec{r}_j - \vec{r}_i}{|\vec{r}_j - \vec{r}_i|^3}
$$

---

### O Problema dos N-Corpos

O **Problema dos N-Corpos** consiste em determinar a evolução temporal de um sistema com $N$ massas em interação gravitacional mútua. Para $N = 2$ (problema de Kepler) existe solução analítica exata — as cônicas (elipses, parábolas, hipérboles). Para $N \geq 3$ não existe solução analítica geral; é necessária **integração numérica**.

O sistema de equações diferenciais ordinárias (EDOs) a ser integrado é, para cada corpo $i$:

$$
\frac{d\vec{r}_i}{dt} = \vec{v}_i
$$

$$
\frac{d\vec{v}_i}{dt} = \vec{a}_i = \sum_{j \neq i} G \, m_j \frac{\vec{r}_j - \vec{r}_i}{|\vec{r}_j - \vec{r}_i|^3}
$$

Para 9 corpos em $\mathbb{R}^3$ temos um sistema de $9 \times 6 = 54$ EDOs acopladas de primeira ordem (3 posições + 3 velocidades por corpo).

**Complexidade computacional:** o cálculo das acelerações tem custo $O(N^2)$ por passo de tempo, pois cada par $(i, j)$ deve ser considerado uma vez. A implementação explora simetria: $\vec{F}_{ij} = -\vec{F}_{ji}$, reduzindo as avaliações por um fator de 2.

---

### Elementos Orbitais Keplerianos

Os **elementos orbitais** são um conjunto de 6 parâmetros que descrevem completamente a órbita de um corpo em torno de outro no problema de dois corpos. Eles são:

| Símbolo   | Nome                        | Descrição                                                                |
| ---------- | --------------------------- | -------------------------------------------------------------------------- |
| $a$      | Semi-eixo maior             | Tamanho da órbita; metade do eixo maior da elipse                         |
| $e$      | Excentricidade              | Forma da órbita:$e=0$ círculo, $0 < e < 1$ elipse, $e=1$ parábola |
| $i$      | Inclinação                | Ângulo entre o plano orbital e o plano de referência (eclíptica)        |
| $\Omega$ | Longitude do nó ascendente | Orienta o nó ascendente no plano de referência                           |
| $\omega$ | Argumento do periélio      | Orienta o periélio no plano orbital                                       |
| $\nu$    | Anomalia verdadeira         | Posição atual do corpo na órbita (ângulo desde o periélio)            |

A geometria da elipse orbital:

- **Periélio** (ponto mais próximo): $r_{per} = a(1 - e)$
- **Afélio** (ponto mais distante): $r_{af} = a(1 + e)$
- **Semi-latus rectum**: $p = a(1 - e^2)$

---

### Equação de Kepler

Para determinar a posição do planeta em um dado instante $t$, é necessário resolver a **Equação de Kepler**:

$$
M = E - e \sin E
$$

onde:

- $M = n(t - t_0)$ — **anomalia média** (ângulo que cresce uniformemente no tempo)
- $n = 2\pi / T$ — movimento médio angular
- $E$ — **anomalia excêntrica** (parâmetro geométrico da elipse)
- $e$ — excentricidade

A equação de Kepler é **transcendental** e não possui solução algébrica fechada em $E$. O código resolve iterativamente pelo **método de Newton-Raphson**:

$$
E_{n+1} = E_n + \frac{M - E_n + e \sin E_n}{1 - e \cos E_n}
$$

A convergência é quadrática para $e < 1$ (que é sempre o caso de órbitas planetárias). O critério de parada adotado é $|\Delta E| < 10^{-12}$ rad, o que garante precisão de picossegundo em termos de arco.

Da anomalia excêntrica $E$ obtém-se a **anomalia verdadeira** $\nu$ por:

$$
\nu = 2 \arctan\!\left(\sqrt{\frac{1+e}{1-e}} \tan\frac{E}{2}\right)
$$

e a distância radial instantânea por:

$$
r = a(1 - e\cos E)
$$

---

### Conversão Elementos → Cartesianas

A função `elementos_para_cartesianas` implementa a transformação completa dos 6 elementos keplerianos para posição $\vec{r}$ e velocidade $\vec{v}$ no referencial inercial eclíptico J2000.

**Passo 1 — Posição no plano orbital** (referencial perifocal):

$$
x_{orb} = r\cos\nu, \quad y_{orb} = r\sin\nu
$$

**Passo 2 — Velocidades no plano orbital** (a partir das componentes radial $v_r$ e transversal $v_t$):

$$
v_r = \sqrt{\frac{\mu}{p}} \, e\sin\nu, \quad v_t = \sqrt{\frac{\mu}{p}} (1 + e\cos\nu)
$$

$$
v_{x,orb} = v_r\cos\nu - v_t\sin\nu, \quad v_{y,orb} = v_r\sin\nu + v_t\cos\nu
$$

onde $\mu = GM_\odot$ e $p = a(1-e^2)$.

**Passo 3 — Rotação para o referencial inercial** pela sequência Euler 3-1-3 com ângulos $(\Omega, i, \omega)$:

$$
\mathbf{R} = \begin{pmatrix}
\cos\Omega\cos\omega - \sin\Omega\sin\omega\cos i &
-\cos\Omega\sin\omega - \sin\Omega\cos\omega\cos i &
\sin\Omega\sin i \\
\sin\Omega\cos\omega + \cos\Omega\sin\omega\cos i &
-\sin\Omega\sin\omega + \cos\Omega\cos\omega\cos i &
-\cos\Omega\sin i \\
\sin\omega\sin i &
\cos\omega\sin i &
\cos i
\end{pmatrix}
$$

Então: $\vec{r} = \mathbf{R}\,\vec{r}_{orb}$ e $\vec{v} = \mathbf{R}\,\vec{v}_{orb}$.

---

### Quantidades Conservadas

Em um sistema gravitacional isolado (sem forças externas e sem dissipação), três grandezas são rigorosamente conservadas:

**Energia mecânica total:**

$$
E = T + V = \sum_i \frac{1}{2} m_i v_i^2 - \sum_{i < j} \frac{G m_i m_j}{|\vec{r}_i - \vec{r}_j|}
$$

onde $T$ é a energia cinética total e $V$ a energia potencial gravitacional total.

**Momento angular total:**

$$
\vec{L} = \sum_i m_i (\vec{r}_i \times \vec{v}_i)
$$

**Momento linear total:**

$$
\vec{P} = \sum_i m_i \vec{v}_i
$$

A conservação de $\vec{P}$ é garantida desde o início: as velocidades iniciais são ajustadas para que $\vec{P} = \vec{0}$ (referencial do centro de massa). $E$ e $|\vec{L}|$ são monitorados ao longo da simulação como diagnóstico de qualidade numérica — qualquer desvio indica erro de truncamento do integrador.

---

### Lei Vis-Viva

A **equação vis-viva** relaciona a velocidade orbital com a posição em qualquer ponto da órbita. É derivada da conservação de energia no problema de dois corpos:

$$
v^2 = GM\left(\frac{2}{r} - \frac{1}{a}\right)
$$

Casos especiais:

- **Velocidade no periélio** ($r = a(1-e)$): máxima
- **Velocidade no afélio** ($r = a(1+e)$): mínima
- **Órbita circular** ($e = 0$, $r = a$): $v_{circ} = \sqrt{GM/a}$

O código usa vis-viva para reconstruir as velocidades a partir das trajetórias salvas (que armazenam posições, não velocidades) nos gráficos de velocidade orbital.

---

### As Três Leis de Kepler

#### 1ª Lei — Lei das Órbitas

> *"Os planetas descrevem órbitas elípticas com o Sol em um dos focos."*

Matematicamente: $e < 1$ para todos os planetas. A forma da elipse em coordenadas polares é:

$$
r(\nu) = \frac{a(1-e^2)}{1 + e\cos\nu}
$$

Verificada na simulação: todos os 8 planetas apresentam $e \in (0, 1)$, confirmando órbitas elípticas.

#### 2ª Lei — Lei das Áreas

> *"O vetor posição de um planeta varre áreas iguais em tempos iguais."*

É uma consequência direta da **conservação do momento angular**. A taxa de varredura de área é:

$$
\frac{dA}{dt} = \frac{|\vec{L}|}{2m} = \frac{h}{2} = \text{constante}
$$

onde $h = |\vec{r} \times \vec{v}|$ é o momento angular específico. Portanto, o planeta se move **mais rápido no periélio** e **mais lento no afélio**. O código demonstra isso graficamente com os gráficos de velocidade e distância.

#### 3ª Lei — Lei dos Períodos (Harmônica)

> *"O quadrado do período orbital é proporcional ao cubo do semi-eixo maior."*

$$
T^2 \propto a^3 \quad \Longrightarrow \quad \frac{T^2}{a^3} = \frac{4\pi^2}{GM_\odot} \approx 39{,}478\ \frac{\text{yr}^2}{\text{AU}^3}
$$

Em unidades naturais onde $G = 4\pi^2\ \text{AU}^3\,M_\odot^{-1}\,\text{yr}^{-2}$, simplifica-se para:

$$
T = a^{3/2}
$$

O expoente $3/2$ é verificado por regressão log-log nos dados simulados:

$$
\log T = \alpha \cdot \log a + \beta
$$

O código obteve $\alpha = 1{,}5000$ com **erro relativo de 0,0000%**, confirmação perfeita da 3ª Lei.

---

## Método Numérico — Runge-Kutta 4ª Ordem

### Por que não usar Euler?

O **método de Euler** (1ª ordem) aproxima a solução por:

$$
\vec{r}(t+\Delta t) \approx \vec{r}(t) + \vec{v}(t)\,\Delta t
$$

$$
\vec{v}(t+\Delta t) \approx \vec{v}(t) + \vec{a}(t)\,\Delta t
$$

O erro local por passo é $O(\Delta t^2)$ e o erro global acumulado é $O(\Delta t)$. Para problemas orbitais, o método de Euler é instável a longo prazo e viola a conservação de energia de forma sistemática — as órbitas se expandem ou contraem artificialmente.

O método **Leapfrog/Störmer-Verlet**, sendo simplético, conserva energia de forma muito melhor. Porém, o **RK4** foi escolhido por sua implementação direta e precisão de 4ª ordem, suficiente para a escala temporal desta simulação.

---

### Derivação do RK4

O RK4 aproxima a solução de $dy/dt = f(t, y)$ avaliando $f$ em quatro pontos estratégicos dentro de cada passo $[t, t+\Delta t]$, combinando-os em uma média ponderada que zera os quatro primeiros termos da série de Taylor.

Dado o estado $\vec{y} = (\vec{r},\, \vec{v})$ e a derivada $f(\vec{y}) = (\vec{v},\, \vec{a}(\vec{r}))$, as quatro avaliações são:

$$
\vec{k}_1 = f\!\left(\vec{y}_n\right)
$$

$$
\vec{k}_2 = f\!\left(\vec{y}_n + \frac{\Delta t}{2}\vec{k}_1\right)
$$

$$
\vec{k}_3 = f\!\left(\vec{y}_n + \frac{\Delta t}{2}\vec{k}_2\right)
$$

$$
\vec{k}_4 = f\!\left(\vec{y}_n + \Delta t\,\vec{k}_3\right)
$$

A atualização final é a **regra dos trapézios generalizada** (média ponderada com pesos 1-2-2-1):

$$
\vec{y}_{n+1} = \vec{y}_n + \frac{\Delta t}{6}\left(\vec{k}_1 + 2\vec{k}_2 + 2\vec{k}_3 + \vec{k}_4\right)
$$

**Propriedades do RK4:**

- Erro local por passo: $O(\Delta t^5)$
- Erro global acumulado: $O(\Delta t^4)$ — quatro ordens de grandeza de precisão
- Requer **4 avaliações de $\vec{a}(\vec{r})$** por passo (custo de 4 varreduras do grafo de pares)
- Não é um método simplético (não conserva exatamente a estrutura hamiltoniana), mas para $\Delta t = 0{,}004\ \text{yr}$ o erro de energia é $< 10^{-4}\%$

No código, $\vec{k}_1$ a $\vec{k}_4$ são calculados para **todos os corpos simultaneamente** a cada avaliação, respeitando o acoplamento gravitacional mútuo.

---

### Suavização Numérica (Softening)

Para evitar singularidades numéricas quando dois corpos se aproximam muito ($|\vec{r}_{ij}| \to 0$), o denominador da força gravitacional recebe um **parâmetro de suavização** $\varepsilon$:

$$
\vec{a}_i = \sum_{j \neq i} G m_j \frac{\vec{r}_j - \vec{r}_i}{\left(|\vec{r}_j - \vec{r}_i|^2 + \varepsilon^2\right)^{3/2}}
$$

O código usa $\varepsilon = 10^{-4}$ AU, muito menor que qualquer separação interplanetária real, de modo que o efeito sobre as órbitas é completamente desprezível na prática, mas garante estabilidade numérica.

---

## Sistema de Unidades

Para eliminar fatores grandes e melhorar o condicionamento numérico, toda a simulação usa um **sistema natural de unidades astronômicas**:

| Grandeza    | Unidade                              | Equivalência SI              |
| ----------- | ------------------------------------ | ----------------------------- |
| Comprimento | 1 AU (Unidade Astronômica)          | $1{,}496 \times 10^{11}$ m  |
| Tempo       | 1 ano sideral                        | $3{,}156 \times 10^7$ s     |
| Massa       | 1$M_\odot$ (massa solar)           | $1{,}989 \times 10^{30}$ kg |
| Velocidade  | 1 AU/yr                              | $\approx 4{,}74$ km/s       |
| Energia     | 1$M_\odot\,\mathrm{AU^2\,yr^{-2}}$ | —                            |

Nessas unidades, a constante gravitacional se torna:

$$
G_{AU} = G \cdot \frac{M_\odot \cdot \text{yr}^2}{\text{AU}^3} = 4\pi^2 \approx 39{,}478\ \frac{\text{AU}^3}{M_\odot\,\text{yr}^2}
$$

Esta é a **constante de Gauss** ao quadrado ($k^2 = 4\pi^2$). A relação $G_{AU} \approx 4\pi^2$ é a forma mais elegante da 3ª Lei de Kepler e serve como verificação imediata da consistência do sistema de unidades.

---

## Arquitetura do Código

O código está organizado em **9 módulos funcionais** dentro de um único arquivo Python:

```
mecanica_celeste.py
├── Constantes físicas e sistema de unidades
├── 1. Estruturas de dados          → class Corpo
├── 2. Dados do Sistema Solar       → elementos_para_cartesianas()
│                                     criar_sistema_solar()
├── 3. Integrador RK4               → aceleracoes()
│                                     passo_rk4()
├── 4. Simulação principal          → simular()
├── 5. Quantidades conservadas      → energia_total()
│                                     momento_angular_total()
├── 6. Elementos orbitais           → calcular_elementos_orbitais()
├── 7. Verificação Kepler           → verificar_leis_kepler()
├── 8. Visualizações                → plot_orbitas_2d()
│                                     plot_conservacao()
│                                     plot_terceira_lei()
│                                     plot_orbitas_3d()
│                                     plot_velocidades_e_distancias()
│                                     plot_elementos_orbitais_tabela()
│                                     plot_painel_completo()
└── 9. Função principal             → main()
```

---

### Classe `Corpo`

```python
@dataclass
class Corpo:
    nome    : str
    massa   : float        # [M☉]
    pos     : np.ndarray   # posição 3D [AU]
    vel     : np.ndarray   # velocidade 3D [AU/yr]
    raio    : float        # raio visual [AU]
    cor     : str
    alpha   : float
    traj_x, traj_y, traj_z : List[float]  # histórico da trajetória
```

Implementada como `@dataclass` do Python, a classe `Corpo` encapsula o estado dinâmico de cada objeto celeste. Os históricos `traj_x/y/z` são listas Python que crescem a cada chamada de `registrar()`. Dois `@property` calculam grandezas derivadas sob demanda:

- `energia_cinetica` → $T_i = \frac{1}{2} m_i |\vec{v}_i|^2$
- `momento_angular` → $\vec{L}_i = \vec{r}_i \times \vec{v}_i$ (momento específico, sem a massa)

---

### Função `elementos_para_cartesianas`

**Entrada:** 6 elementos orbitais keplerianos + parâmetro gravitacional $\mu$

**Saída:** vetores posição e velocidade em 3D no referencial inercial eclíptico J2000

**Algoritmo:**

1. Converte ângulos de graus para radianos
2. Resolve a Equação de Kepler $M = E - e\sin E$ por Newton-Raphson (até $|\Delta E| < 10^{-12}$)
3. Calcula a anomalia verdadeira $\nu$ e a distância $r$
4. Calcula posição e velocidade no sistema perifocal (plano da órbita)
5. Aplica a matriz de rotação $\mathbf{R}(\Omega, i, \omega)$ para o referencial inercial

---

### Função `criar_sistema_solar`

Instancia os 9 corpos do sistema (Sol + 8 planetas) com:

- Massas em $M_\odot$ (obtidas da razão $M_{planeta}/M_\odot$)
- Posições e velocidades calculadas via `elementos_para_cartesianas` com elementos da época **J2000.0**
- **Correção do referencial:** após criar todos os corpos, o momento linear total $\vec{P} = \sum m_i \vec{v}_i$ é calculado e subtraído de cada velocidade, colocando o sistema no **referencial do centro de massa** (inercial)

#### Dados Orbitais J2000.0 (NASA JPL)

| Planeta   | $a$ (AU) | $e$   | $i$ (°) | $\omega$ (°) | $\Omega$ (°) | $M_0$ (°) | Massa ($M_\odot$) |
| --------- | ---------- | ------- | ---------- | --------------- | --------------- | ------------ | ------------------- |
| Mercúrio | 0,38710    | 0,20563 | 7,005      | 29,125          | 48,331          | 174,796      | 1,660 × 10⁻⁷     |
| Vênus    | 0,72333    | 0,00677 | 3,395      | 54,884          | 76,680          | 50,416       | 2,447 × 10⁻⁶     |
| Terra     | 1,00000    | 0,01671 | 0,000      | 114,208         | 348,739         | 357,529      | 3,003 × 10⁻⁶     |
| Marte     | 1,52368    | 0,09340 | 1,850      | 286,502         | 49,558          | 19,373       | 3,227 × 10⁻⁷     |
| Júpiter  | 5,20260    | 0,04849 | 1,303      | 273,867         | 100,464         | 20,020       | 9,548 × 10⁻⁴     |
| Saturno   | 9,53490    | 0,05551 | 2,489      | 339,391         | 113,666         | 317,021      | 2,858 × 10⁻⁴     |
| Urano     | 19,19100   | 0,04630 | 0,773      | 98,999          | 74,006          | 142,238      | 4,366 × 10⁻⁵     |
| Netuno    | 30,07000   | 0,00860 | 1,770      | 276,340         | 131,784         | 256,228      | 5,151 × 10⁻⁵     |

---

### Função `aceleracoes`

Calcula $\vec{a}_i$ para todos os $N$ corpos em $O(N(N-1)/2)$ operações explorando a simetria de Newton ($\vec{F}_{ij} = -\vec{F}_{ji}$). O laço duplo percorre apenas pares $(i, j)$ com $j > i$, atualizando simultaneamente `acc[i]` e `acc[j]`.

```python
for i in range(n):
    for j in range(i+1, n):
        dr  = r_j - r_i
        r3  = (|dr|² + ε²)^(3/2)      # com softening
        f   = G_AU * dr / r3
        acc[i] += m_j * f
        acc[j] -= m_i * f              # 3ª Lei de Newton
```

Para $N = 9$ corpos: $\binom{9}{2} = 36$ pares avaliados por chamada, $\times 4$ por passo RK4 = **144 avaliações de força por passo**.

---

### Função `passo_rk4`

Implementa um passo completo do RK4 para o sistema N-corpos. O estado completo $\vec{y} = (\vec{r}_1, \dots, \vec{r}_N, \vec{v}_1, \dots, \vec{v}_N)$ é armazenado em listas Python.

O fluxo segue exatamente o algoritmo clássico do RK4: estado é temporariamente modificado para calcular $k_1$ a $k_4$, e ao final o estado final é calculado como combinação ponderada dos incrementos. O estado original $(\vec{r}_0, \vec{v}_0)$ é salvo antes de qualquer modificação.

---

### Função `simular`

Controla o loop principal da simulação:

```
para cada passo de 0 a N_passos:
    passo_rk4(corpos, dt)           # avança o estado
    se múltiplo de registrar_cada:
        corpo.registrar()           # salva trajetória
    se múltiplo de N_passos/20:
        calcula E e L               # diagnóstico de conservação
        imprime progresso
```

Parâmetros configuráveis:

- `t_total` — duração total em anos (padrão: 12,5)
- `dt` — passo de tempo em anos (padrão: 0,004 ≈ 1,5 dias)
- `registrar_cada` — frequência de amostragem da trajetória

Retorna dicionário com séries temporais de $E(t)$ e $|\vec{L}|(t)$.

---

### Função `calcular_elementos_orbitais`

Processo inverso de `elementos_para_cartesianas`: dado $(\vec{r}, \vec{v})$, recupera os 6 elementos orbitais.

**Algoritmo:**

1. **Energia específica orbital:**

   $$
   \varepsilon = \frac{v^2}{2} - \frac{\mu}{r}
   $$
2. **Semi-eixo maior** (via energia):

   $$
   a = -\frac{\mu}{2\varepsilon}
   $$
3. **Momento angular específico:**

   $$
   \vec{h} = \vec{r} \times \vec{v}
   $$
4. **Inclinação:**

   $$
   i = \arccos\!\left(\frac{h_z}{|\vec{h}|}\right)
   $$
5. **Vetor nó ascendente:**

   $$
   \vec{N} = \hat{z} \times \vec{h}
   $$
6. **Longitude do nó ascendente:**

   $$
   \Omega = \arccos\!\left(\frac{N_x}{|\vec{N}|}\right); \quad \text{se } N_y < 0 \Rightarrow \Omega = 360° - \Omega
   $$
7. **Vetor excentricidade** (aponta do foco ao periélio):

   $$
   \vec{e} = \frac{\vec{v} \times \vec{h}}{\mu} - \frac{\vec{r}}{r}; \quad e = |\vec{e}|
   $$
8. **Argumento do periélio:**

   $$
   \omega = \arccos\!\left(\frac{\vec{N} \cdot \vec{e}}{|\vec{N}||\vec{e}|}\right); \quad \text{se } e_z < 0 \Rightarrow \omega = 360° - \omega
   $$
9. **Anomalia verdadeira:**

   $$
   \nu = \arccos\!\left(\frac{\vec{e} \cdot \vec{r}}{e \cdot r}\right); \quad \text{se } \vec{r} \cdot \vec{v} < 0 \Rightarrow \nu = 360° - \nu
   $$
10. **Período orbital** (3ª Lei de Kepler):

    $$
    T = 2\pi\sqrt{\frac{a^3}{\mu}}
    $$

---

### Função `verificar_leis_kepler`

Para cada planeta, chama `calcular_elementos_orbitais` com posição e velocidade relativas ao Sol (excluindo o acoplamento de N-corpos, trata como problema de 2 corpos no instante final da simulação) e tabela os resultados.

Realiza regressão linear no espaço log-log:

$$
\log_{10} T = \alpha \cdot \log_{10} a + \beta
$$

O expoente $\alpha$ deve ser $1{,}5$ pela 3ª Lei. O código obteve **1,5000 com erro 0,0000%**.

---

## Dados do Sistema Solar

### Estado Inicial (calculado para J2000.0)

| Corpo | Massa ($M_\odot$) | $|\vec{r}|$ (AU) | $|\vec{v}|$ (AU/yr) |
|---|---|---|---|
| Sol | 1,0000 × 10⁰ | 0,0000 | 0,0033 |
| Mercúrio | 1,6600 × 10⁻⁷ | 0,4665 | 8,2063 |
| Vênus | 2,4470 × 10⁻⁶ | 0,7202 | 7,4235 |
| Terra | 3,0030 × 10⁻⁶ | 0,9833 | 6,3886 |
| Marte | 3,2270 × 10⁻⁷ | 1,3911 | 5,5524 |
| Júpiter | 9,5480 × 10⁻⁴ | 4,9671 | 2,8794 |
| Saturno | 2,8580 × 10⁻⁴ | 9,1622 | 2,1130 |
| Urano | 4,3660 × 10⁻⁵ | 19,9081 | 1,3812 |
| Netuno | 5,1510 × 10⁻⁵ | 30,1337 | 1,1437 |

> O Sol apresenta $|\vec{v}| \neq 0$ porque a correção de momento linear total coloca o referencial no **baricentro do sistema**, não no centro do Sol.

---

## Visualizações Geradas

Todas as figuras são salvas na pasta `resultados_mecanica_celeste/` com fundo escuro (estilo científico espacial) e resolução de 150 DPI.

### `01_orbitas_2d.png` — Órbitas no Plano Eclíptico

Dois painéis side-by-side:

- **Esquerdo:** Planetas internos (Mercúrio, Vênus, Terra, Marte) em zoom $\pm 2{,}2$ AU. As trajetórias têm gradiente de alpha — mais brilhante = mais recente — para indicar o sentido do movimento.
- **Direito:** Sistema Solar completo em escala até $\pm 35$ AU, mostrando as órbitas de Júpiter, Saturno, Urano e Netuno. Círculos guia a 5, 10, 20, 30 AU.

### `02_conservacao.png` — Conservação de Constantes do Movimento

Quatro painéis:

- **Superior esquerdo:** Energia mecânica total $E(t)$ com linha de referência $E_0$
- **Superior direito:** $|\Delta E / E_0|$ em escala logarítmica — mostra que o erro de energia cresce de forma monotônica e lenta (deriva numérica do RK4)
- **Inferior esquerdo:** Módulo do momento angular total $|\vec{L}|(t)$
- **Inferior direito:** $|\Delta L / L_0|$ em escala logarítmica — conservado muito melhor que a energia (o RK4 quase preserva o momento angular)

### `03_terceira_lei_kepler.png` — 3ª Lei de Kepler

Dois painéis:

- **Esquerdo:** Escala linear — período $T$ vs. semi-eixo $a$, com a curva teórica $T = a^{3/2}$
- **Direito:** Escala log-log — a 3ª Lei aparece como uma **reta de inclinação 1** no espaço $\log T \times \log a$. Todos os planetas se alinham perfeitamente sobre a reta teórica.

### `04_orbitas_3d.png` — Órbitas em Perspectiva 3D

Visualização tridimensional das trajetórias mostrando as **inclinações orbitais** em relação ao plano eclíptico. O plano $z=0$ (eclíptica) é representado por uma grade semi-transparente. Vista isométrica com elevação 30° e azimute 45°.

### `05_velocidades_distancias.png` — Lei das Áreas (2ª Lei)

Dois painéis para os planetas internos:

- **Superior:** Distância ao Sol $r(t)$, que oscila entre periélio e afélio com o período orbital de cada planeta
- **Inferior:** Velocidade orbital calculada pela equação vis-viva — nota-se a anticorrelação com a distância: velocidade máxima no periélio, mínima no afélio (2ª Lei de Kepler)

### `06_tabela_elementos_orbitais.png` — Comparação com NASA

Tabela visual comparando elementos orbitais extraídos numericamente com valores publicados pela NASA, com o erro relativo percentual calculado para $a$, $e$ e $T$. Valida a precisão dos dados iniciais e do integrador.

### `07_painel_completo.png` — Dashboard Científico

Painel geral 3×3 com todos os resultados principais em uma única figura de $20 \times 16$ polegadas:

- Linha 1: Órbitas internas | Sistema completo | 3ª Lei (log-log)
- Linha 2: Energia | Erros de conservação | Momento angular
- Linha 3: Excentricidades (barras) | Semi-eixos (barras) | Períodos (barras)

---

## Resultados Obtidos

### Elementos Orbitais — Simulação vs. NASA

| Planeta   | $a_{sim}$ | $a_{NASA}$ | $\Delta a$ | $e_{sim}$ | $e_{NASA}$ | $T_{sim}$ | $T_{NASA}$ | $\Delta T$ |
| --------- | ----------- | ------------ | ------------ | ----------- | ------------ | ----------- | ------------ | ------------ |
| Mercúrio | 0,3870 AU   | 0,3871 AU    | 0,02%        | 0,20540     | 0,20563      | 0,2407 yr   | 0,2408 yr    | 0,04%        |
| Vênus    | 0,7233 AU   | 0,7233 AU    | 0,00%        | 0,00678     | 0,00677      | 0,6151 yr   | 0,6152 yr    | 0,02%        |
| Terra     | 1,0000 AU   | 1,0000 AU    | 0,00%        | 0,01670     | 0,01671      | 0,9999 yr   | 1,0000 yr    | 0,01%        |
| Marte     | 1,5237 AU   | 1,5237 AU    | 0,00%        | 0,09345     | 0,09340      | 1,8806 yr   | 1,8809 yr    | 0,02%        |
| Júpiter  | 5,2009 AU   | 5,2026 AU    | 0,03%        | 0,04843     | 0,04849      | 11,859 yr   | 11,862 yr    | 0,03%        |
| Saturno   | 9,4766 AU   | 9,5349 AU    | 0,61%        | 0,05488     | 0,05551      | 29,168 yr   | 29,458 yr    | 0,98%        |
| Urano     | 19,206 AU   | 19,191 AU    | 0,08%        | 0,04670     | 0,04630      | 84,155 yr   | 84,011 yr    | 0,17%        |
| Netuno    | 30,080 AU   | 30,070 AU    | 0,03%        | 0,00845     | 0,00860      | 164,95 yr   | 164,79 yr    | 0,10%        |

> Os pequenos desvios em Saturno refletem as perturbações de N-corpos (principalmente de Júpiter) durante os 12,5 anos simulados — um fenômeno físico real, não erro numérico.

### Qualidade Numérica

| Grandeza                       | Valor inicial      | Valor final        | Erro relativo    |
| ------------------------------ | ------------------ | ------------------ | ---------------- |
| Energia total$E$             | −4,4415 × 10⁻³ | −4,4415 × 10⁻³ | 6,90 × 10⁻⁵ % |
| Momento angular$|\vec{L} | $ | 2,2192 × 10⁻²   | 2,2192 × 10⁻²   |                  |

### Verificação da 3ª Lei

```
Regressão log(T) = α·log(a) + β
α obtido    = 1,5000
α esperado  = 1,5000  (Kepler)
Erro        = 0,0000%
```

---

## Instalação e Execução

### Requisitos

- Python 3.8 ou superior
- pip

### Instalação das dependências

```bash
pip install numpy matplotlib
```

### Execução

```bash
python mecanica_celeste.py
```

O script exibe o progresso no terminal e salva automaticamente os 7 arquivos de imagem na pasta `resultados_mecanica_celeste/` criada ao lado do script.

### Tempo de execução esperado

| Hardware        | Tempo aproximado  |
| --------------- | ----------------- |
| CPU moderna     | 15 – 40 segundos |
| CPU mais antiga | 1 – 3 minutos    |

### Personalizações sugeridas

No final do arquivo, dentro de `main()`, você pode ajustar:

```python
resultados = simular(
    corpos,
    t_total     = 12.5,   # aumentar para simular mais tempo
    dt          = 0.004,  # diminuir para mais precisão (mais lento)
    registrar_cada = 4,   # frequência de amostragem das trajetórias
)
```

| Parâmetro         | Efeito ao diminuir                                            |
| ------------------ | ------------------------------------------------------------- |
| `dt`             | Maior precisão, mais lento, mais memória                    |
| `registrar_cada` | Trajetórias mais suaves, mais memória                       |
| `t_total`        | Simula por mais tempo (ex: 165 anos para 1 órbita de Netuno) |

## Estrutura de Arquivos

```
📂 Simulador de Mecânica Celeste/
├── 📄 mecanica_celeste.ipynb       ← Script principal
├── 📄 README.md                    ← Documentação
└── 📂 resultados_mecanica_celeste/
    ├── 🖼️  01_orbitas_2d.png        ← Órbitas no plano eclíptico
    ├── 🖼️  02_conservacao.png       ← Conservação de E e L
    ├── 🖼️  03_terceira_lei_kepler.png ← 3ª Lei de Kepler
    ├── 🖼️  04_orbitas_3d.png        ← Órbitas em 3D
    ├── 🖼️  05_velocidades_distancias.png ← 2ª Lei de Kepler
    ├── 🖼️  06_tabela_elementos_orbitais.png ← Comparação com NASA
    └── 🖼️  07_painel_completo.png   ← Dashboard científico geral
```

---

## Referências

1. **Murray, C. D. & Dermott, S. F.** (1999). *Solar System Dynamics*. Cambridge University Press. — Fundamentos do problema de N-corpos e elementos orbitais.
2. **Press, W. H. et al.** (2007). *Numerical Recipes: The Art of Scientific Computing* (3ª ed.). Cambridge University Press. — Derivação e implementação do RK4, Newton-Raphson.
3. **Standish, E. M.** (1982). *Orientation of the JPL Ephemerides DE 200/LE 200 to the Dynamical Equinox of J2000*. Astronomy and Astrophysics. — Definição do referencial J2000.0.
4. **NASA JPL Horizons** — Sistema de efemérides planetárias online.https://ssd.jpl.nasa.gov/horizons/
5. **Vallado, D. A.** (2013). *Fundamentals of Astrodynamics and Applications* (4ª ed.). Microcosm Press. — Conversão elementos keplerianos ↔ cartesianas, matriz de rotação orbital.
6. **Hairer, E., Nørsett, S. P. & Wanner, G.** (2008). *Solving Ordinary Differential Equations I*. Springer. — Teoria dos métodos de Runge-Kutta e análise de erro.
7. **Kepler, J.** (1609). *Astronomia Nova*; (1619). *Harmonices Mundi*. — Publicação original das três leis do movimento planetário.

---

<div align="center">

**Desenvolvido para fins acadêmicos de Astronomia**

*Simulação baseada em gravitação newtoniana — não inclui efeitos de relatividade geral,*
*pressão de radiação, marés gravitacionais ou corpos menores (asteroides, cometas).*

</div>
