import streamlit as st
import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

st.set_page_config(page_title="Modelo Geomecânico 3D", layout="wide")

st.title("🛢️ Modelo Geomecânico 3D + σθ + Círculo de Mohr")

# ================================
# ENTRADAS
# ================================
st.sidebar.header("Modelo Geomecânico e direção de perfuraão")

tensao_vertical = st.sidebar.number_input("Tensão vertical (psi)", value=15000)
tensao_h_min = st.sidebar.number_input("Tensão horizontal mínima (psi)", value=8000)
tensao_h_max = st.sidebar.number_input("Tensão horizontal máxima (psi)", value=9600)
pplbgal = st.sidebar.number_input("Pressão de poros (lb/gal)", value=8.0)
pesod_fluido_lb_gal = st.sidebar.number_input("Peso do fluido (lb/gal)", value=9.0)
prof = st.sidebar.number_input("Profundidade (m)", value=4000)

op = st.sidebar.selectbox(
    "Direção de Perfuração",
    ("1 - Tensão Vertical", "2 - SHmax", "3 - SHmin")
)

if op.startswith("1"): opcao_marcacao = "vertical"
elif op.startswith("2"): opcao_marcacao = "hmax"
else: opcao_marcacao = "hmin"

peso_fluido_psi = pesod_fluido_lb_gal * 0.1704 * prof
pp_psi = pplbgal * 0.1704 * prof

# ================================
# FUNÇÃO σθ
# ================================
def σ_θ_(r, θ_graus, a, σ_xx, σ_yy, τ_xy, p_w):
    θ = math.radians(θ_graus)
    termo1 = ((σ_xx + σ_yy) / 2) * (1 + (a**2 / r**2))
    termo2 = ((σ_xx - σ_yy) / 2) * (1 + (3 * (a**4 / r**4))) * math.cos(2 * θ)
    termo3 = τ_xy * (1 + (3 * (a**4 / r**4))) * math.sin(2 * θ)
    termo4 = p_w * (a**2 / r**2)
    return termo1 - termo2 - termo3 - termo4

lista_theta = []
lista_sigma_theta = []

if opcao_marcacao == "vertical":
    σxx = tensao_h_min
    σyy = tensao_h_max
elif opcao_marcacao == "hmax":
    σxx = tensao_h_min
    σyy = tensao_vertical
elif opcao_marcacao == "hmin":
    σxx = tensao_h_max
    σyy = tensao_vertical

for θ in range(360):
    σθ = σ_θ_(1, θ, 1, σxx, σyy, 0, peso_fluido_psi) - pp_psi
    lista_theta.append(θ)
    lista_sigma_theta.append(σθ)

df = pd.DataFrame({
    "theta": lista_theta,
    "sigma_theta": lista_sigma_theta
})

sigma_min = df["sigma_theta"].min()
sigma_max = df["sigma_theta"].max()
theta_min = df.loc[df["sigma_theta"] == sigma_min, "theta"].values[0]
theta_max = df.loc[df["sigma_theta"] == sigma_max, "theta"].values[0]

# ============================
# Função para desenhar círculo
# ============================
def desenhar_circulo(ax, face_vertices, radius=0.5):
    face = np.array(face_vertices)
    center = face.mean(axis=0)
    A, B, D = face[0], face[1], face[3]

    v1 = B - A
    v2 = D - A
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)

    e1 = v1 / np.linalg.norm(v1)
    e2 = np.cross(normal, e1)
    e2 = e2 / np.linalg.norm(e2)

    theta = np.linspace(0, 2*np.pi, 200)
    circle = np.array([center + radius * (np.cos(t)*e1 + np.sin(t)*e2) for t in theta])

    ax.plot(circle[:, 0], circle[:, 1], circle[:, 2], color='black', linewidth=4, zorder=10)

# ================================
# 1) FIGURA DO CUBO 3D
# ================================
def figura_cubo():
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection='3d')

    r = [-1, 1]
    vertices = np.array([[x, y, z] for x in r for y in r for z in r])

    faces = [
        [vertices[j] for j in [0,1,3,2]],  # 0 - frente (x=-1)
        [vertices[j] for j in [4,5,7,6]],  # 1 - fundo  (x=+1)
        [vertices[j] for j in [0,1,5,4]],  # 2 - direita (y=-1)
        [vertices[j] for j in [2,3,7,6]],  # 3 - esquerda (y=+1)
        [vertices[j] for j in [1,3,7,5]],  # 4 - topo (z=-1)
        [vertices[j] for j in [0,2,6,4]],  # 5 - base (z=+1)
    ]

    ax.add_collection3d(
        Poly3DCollection(faces, facecolors='lightgray',
                         linewidths=1, edgecolors='black', alpha=0.5)
    )

    # ================================
    # Seleciona a face do círculo
    # ================================
    if opcao_marcacao == "vertical":
        face_idx = 4  # topo
    elif opcao_marcacao == "hmax":
        face_idx = 1  # direita
    elif opcao_marcacao == "hmin":
        face_idx = 3  # esquerda

    face_escolhida = faces[face_idx]
    desenhar_circulo(ax, face_escolhida, radius=0.4)

    # Vetores de tensão
    escala = 0.6
    ax.quiver(0,0,2.5,0,0,-escala,color='red')
    ax.text(0,0,2.5,f"σv={tensao_vertical:.0f}",color='red')

    ax.quiver(2.5,0,0,-escala,0,0,color='blue')
    ax.text(2.5,0,0,f"SHmax={tensao_h_max:.0f}",color='blue')

    ax.quiver(0,2.5,0,0,-escala,0,color='green')
    ax.text(0,2.5,0,f"Shmin={tensao_h_min:.0f}",color='green')

    ax.set_title("Modelo Geomecânico 3D")
    ax.view_init(25,35)

    return fig

# ================================
# 2) σθ x θ
# ================================
def figura_sigmatheta():
    fig = plt.figure(figsize=(4, 4))
    plt.plot(df["theta"], df["sigma_theta"], color="blue")

    plt.scatter(theta_min, sigma_min, color="red", s=70,
                label=f"Min ({theta_min}°, {sigma_min:.0f})")
    plt.scatter(theta_max, sigma_max, color="green", s=70,
                label=f"Max ({theta_max}°, {sigma_max:.0f})")

    plt.legend()
    plt.xlabel("θ (graus)")
    plt.ylabel("σθ (psi)")
    plt.title("σθ x θ")
    plt.grid(True)

    return fig

# ================================
# 3) POLAR σθ
# ================================
def figura_polar():
    fig = plt.figure(figsize=(4,4))
    ax = plt.subplot(111, polar=True)

    theta_rad = np.deg2rad(df["theta"])
    sigma = df["sigma_theta"]

    cmap = LinearSegmentedColormap.from_list("t", ["green","yellow","red"])
    r = np.ones_like(theta_rad)

    sc = ax.scatter(theta_rad, r, c=sigma, cmap=cmap)
    plt.colorbar(sc).set_label("σθ (psi)")

    ax.set_rticks([])
    ax.set_title("Distribuição de σθ ao redor do poço")

    return fig

# ================================
# 4) CÍRCULO DE MOHR
# ================================
def figura_mohr():
    fig = plt.figure(figsize=(4,4))

    sigMax = sigma_max
    sigMin = peso_fluido_psi
    centro = (sigMax + sigMin)/2
    raio = (sigMax - sigMin)/2
    tau_max = raio

    theta = np.linspace(0,2*np.pi,300)
    sigma = centro + raio * np.cos(theta)
    tau = raio * np.sin(theta)

    plt.plot(sigma, tau, 'b', label='Círculo de Mohr')

    plt.plot(centro,0,'ro',label=f"Centro={centro:.0f}")
    plt.plot(sigMax,0,'ms',label=f"σmax={sigMax:.0f}")
    plt.plot(sigMin,0,'cs',label=f"σmin={sigMin:.0f}")
    plt.plot(centro,tau_max,'go',label=f"τmax={tau_max:.0f}")

    plt.title("Círculo de Mohr")
    plt.xlabel("σ (psi)")
    plt.ylabel("τ (psi)")
    plt.grid(True)
    plt.legend()
    plt.axis("equal")

    return fig

# ================================
# LAYOUT – 2 FIGURAS POR LINHA
# ================================
col1, col2 = st.columns(2)
with col1: st.pyplot(figura_cubo())
with col2: st.pyplot(figura_sigmatheta())

col3, col4 = st.columns(2)
with col3: st.pyplot(figura_polar())
with col4: st.pyplot(figura_mohr())
