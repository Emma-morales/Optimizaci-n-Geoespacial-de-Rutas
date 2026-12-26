import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.lines import Line2D
import osmnx as ox
from sklearn.cluster import KMeans
import networkx as nx

# 1. CARGA Y PREPARACIÓN DE DATOS (SE EJECUTA UNA SOLA VEZ)
print("Cargando datos geográficos de la Comuna 2... (esto puede tardar unos segundos)")
lugar = "Comuna 2 Santa Cruz, Medellín, Colombia"

# Límite proyectado
comuna2_boundary = ox.geocode_to_gdf(lugar)
comuna2_boundary_m = comuna2_boundary.to_crs(epsg=3116)

# Edificaciones proyectadas
tags = {'building': True}
casas = ox.features_from_place(lugar, tags=tags)
casas_m = casas.to_crs(epsg=3116)
casas_puntos_m = casas_m.centroid
coordenadas_xy = np.column_stack((casas_puntos_m.geometry.x, casas_puntos_m.geometry.y))

# Red vial proyectada y fuertemente conectada (respetando sentidos de vías)
red_vial = ox.graph_from_place(lugar, network_type='drive')
red_vial_m = ox.project_graph(red_vial, to_crs='EPSG:3116')
componentes_fuertes = max(nx.strongly_connected_components(red_vial_m), key=len)
red_vial_m = red_vial_m.subgraph(componentes_fuertes).copy()

print(f"Datos listos. Total casas: {len(coordenadas_xy)}. Iniciando visor interactivo...")


# 2. FUNCIONES DE OPTIMIZACIÓN Y TSP
def resolver_tsp_2opt_asimetrico(matriz_dist):
    n = len(matriz_dist)
    visitados = [False] * n
    ruta = [0]
    visitados[0] = True

    for _ in range(n - 1):
        ultimo = ruta[-1]
        siguiente = min(
            [idx for idx in range(n) if not visitados[idx]],
            key=lambda idx: matriz_dist[ultimo, idx]
        )
        ruta.append(siguiente)
        visitados[siguiente] = True

    def calcular_costo(r):
        return sum(matriz_dist[r[k], r[k + 1]] for k in range(len(r) - 1)) + matriz_dist[r[-1], r[0]]

    mejora = True
    while mejora:
        mejora = False
        costo_actual = calcular_costo(ruta)
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                nueva_ruta = ruta[:i] + ruta[i:j][::-1] + ruta[j:]
                nuevo_costo = calcular_costo(nueva_ruta)
                if nuevo_costo < costo_actual:
                    ruta = nueva_ruta
                    costo_actual = nuevo_costo
                    mejora = True
                    break
            if mejora:
                break
    return ruta


# 3. INTERFAZ GRÁFICA CON SLIDER
fig, ax = plt.subplots(figsize=(12, 9))
plt.subplots_adjust(bottom=0.15)  # Espacio para la barra inferior

# Crear el área del widget deslizante
ax_slider = plt.axes([0.25, 0.03, 0.50, 0.03], facecolor='#e0e0e0')
slider_k = Slider(
    ax=ax_slider,
    label='Clusters (K): ',
    valmin=2,
    valmax=50,
    valinit=10,
    valstep=1,
    color='#FF5722'
)


def actualizar_mapa(val):
    ax.clear()
    n_clusters = int(slider_k.val)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(coordenadas_xy)
    centroides = kmeans.cluster_centers_

    # Nodos más cercanos
    nodos_centroides = [ox.nearest_nodes(red_vial_m, X=c[0], Y=c[1]) for c in centroides]

    # Matriz de distancias viales
    matriz_dist = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        for j in range(n_clusters):
            if i != j:
                matriz_dist[i, j] = nx.shortest_path_length(
                    red_vial_m, source=nodos_centroides[i], target=nodos_centroides[j], weight='length'
                )

    # TSP 2-Opt
    orden_clusters = resolver_tsp_2opt_asimetrico(matriz_dist)
    orden_clusters.append(orden_clusters[0])

    # Trazar ruta continua
    nodo_ruta_completa = []
    distancia_total_m = 0
    for k in range(len(orden_clusters) - 1):
        u = nodos_centroides[orden_clusters[k]]
        v = nodos_centroides[orden_clusters[k + 1]]
        tramo = nx.shortest_path(red_vial_m, u, v, weight='length')
        distancia_total_m += matriz_dist[orden_clusters[k], orden_clusters[k + 1]]

        if not nodo_ruta_completa:
            nodo_ruta_completa.extend(tramo)
        else:
            nodo_ruta_completa.extend(tramo[1:])

    # Renderizado gráfico
    comuna2_boundary_m.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=1.8)
    ox.plot_graph(red_vial_m, ax=ax, node_size=0, edge_color='#cccccc', edge_linewidth=0.7, show=False, close=False)

    # Dibujar la ruta vial resaltada
    ox.plot_graph_route(
        red_vial_m, nodo_ruta_completa, ax=ax, route_color='#FF5722',
        route_linewidth=3.2, route_alpha=0.85, show=False, close=False
    )

    # Casas
    ax.scatter(coordenadas_xy[:, 0], coordenadas_xy[:, 1], c=labels, cmap='tab20', s=4, alpha=0.6, zorder=3)

    # Centroides
    ax.scatter(centroides[:, 0], centroides[:, 1], c='black', marker='X', s=120, zorder=5)

    # Numeración de la secuencia
    for orden, idx_cluster in enumerate(orden_clusters[:-1]):
        c = centroides[idx_cluster]
        ax.annotate(
            f"{orden + 1}", (c[0], c[1]),
            textcoords="offset points", xytext=(0, 5), ha='center',
            fontsize=8, fontweight='bold', color='black',
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#FF5722", lw=1.2),
            zorder=6
        )

    # Leyenda
    elementos_leyenda = [
        Line2D([0], [0], color='red', lw=2, label='Límite Comuna 2'),
        Line2D([0], [0], color='#FF5722', lw=3, label='Ruta Camión de Basura'),
        Line2D([0], [0], marker='o', color='w', label=f'Casas (Clusters K={n_clusters})', markerfacecolor='#1f77b4',
               markersize=6),
        Line2D([0], [0], marker='X', color='w', label='Centroides / Paradas', markerfacecolor='black', markersize=9)
    ]
    ax.legend(handles=elementos_leyenda, loc='upper right', framealpha=0.9)

    ax.set_title(
        f"Optimización Dinámica de Rutas (Comuna 2)\nK = {n_clusters} Sectores | Distancia Total: {distancia_total_m / 1000:.2f} km",
        fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.3)
    fig.canvas.draw_idle()


# Conectar el evento del Slider a la función de actualización
slider_k.on_changed(actualizar_mapa)

# Dibujar la primera versión (K=10)
actualizar_mapa(10)

plt.show()
