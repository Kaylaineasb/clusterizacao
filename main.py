import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

# --- ETAPA 1: PREPARAÇÃO E CARREGAMENTO DOS DADOS ---

# O arquivo 'lojas_clientes.txt' possui duas colunas: Renda Mensal e Compras Mensais.
# Vamos carregar esses dados usando o pandas.
# Nota: O arquivo parece ter um ponto de dados quebrado em duas linhas no final.
# O código abaixo lida com isso ao ler os dados.
try:
    # Tenta ler o arquivo com espaços como delimitador e nomeia as colunas.
    data = pd.read_csv('lojas_clientes.txt', sep='\s+', header=None, names=['RendaMensal', 'ComprasMensais'])
    # Remove qualquer linha que possa ter ficado com valores nulos após a leitura
    data.dropna(inplace=True)
except Exception as e:
    print(f"Erro ao ler o arquivo: {e}")

print("Dados carregados com sucesso!")
print(data.head())

# --- QUESTÃO 1: APLICAR K-MEANS PARA k=3 ---
# O K-Means funciona da seguinte forma:
# 1. Escolha dos centróides iniciais: O método mais comum é o 'k-means++', que escolhe
#    os centróides iniciais de forma inteligente para acelerar a convergência.
#    Ele seleciona o primeiro centróide aleatoriamente e os seguintes com base
#    em uma probabilidade proporcional à distância quadrada do ponto em relação
#    ao centróide mais próximo já escolhido.
# 2. Atualização: O algoritmo repete dois passos:
#    a. Atribuição: Cada ponto é atribuído ao cluster do centróide mais próximo.
#    b. Atualização: O centróide de cada cluster é recalculado como a média de
#       todos os pontos atribuídos a ele.
#    Isso continua até que as atribuições não mudem mais ou um número máximo
#    de iterações seja atingido.

kmeans_k3 = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_k3.fit(data)

# Agrupamento (labels) e centróides finais
labels_k3 = kmeans_k3.labels_
centroids_k3 = kmeans_k3.cluster_centers_

print("\n--- Resultados K-Means (k=3) ---")
print("Centróides Finais:")
print(centroids_k3)

# --- QUESTÃO 2: CALCULAR A INÉRCIA ---
# A inércia mede a soma das distâncias quadradas das amostras para o centro do
# cluster mais próximo. É uma medida de quão coesos são os clusters.
# Inércia = Σ(distância(ponto_i, centróide_do_seu_cluster)^2)
inertia_k3 = kmeans_k3.inertia_
print(f"\nInércia para k=3: {inertia_k3:.2f}")

# --- QUESTÃO 3: MÉTODO DO COTOVELO (ELBOW METHOD) ---
# A inércia para diferentes valores de 'k' (de 1 a 8) para encontrar o número ideal de clusters.
inertias = []
k_range = range(1, 9)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(data)
    inertias.append(kmeans.inertia_)

print("\n--- Resultados do Método do Cotovelo ---")
for k, inertia in zip(k_range, inertias):
    print(f"k={k}, Inércia={inertia:.2f}")

# --- QUESTÃO 4: APLICAR DBSCAN ---
# O DBSCAN (Density-Based Spatial Clustering of Applications with Noise) agrupa
# pontos que estão densamente compactados, marcando como outliers pontos que
# estão sozinhos em regiões de baixa densidade.
# Parâmetros principais:
# - eps (epsilon): A distância máxima entre dois pontos para que um seja
#   considerado vizinho do outro. Se for muito pequeno, a maioria dos pontos
#   será considerada ruído. Se for muito grande, os clusters podem se fundir.
# - min_samples: O número mínimo de pontos em uma vizinhança (definida por eps)
#   para que um ponto seja considerado um "ponto central" (core point). Valores
#   mais altos indicam clusters mais densos.

# Testando alguns valores para eps e min_samples
dbscan = DBSCAN(eps=1.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(data)

n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_noise = list(dbscan_labels).count(-1)

print("\n--- Resultados do DBSCAN ---")
print(f"Parâmetros: eps=1.5, min_samples=5")
print(f"Número de clusters encontrados: {n_clusters_dbscan}")
print(f"Número de pontos de ruído (outliers): {n_noise}")

# --- QUESTÃO 5: COEFICIENTE DE SILHUETA ---
# O Coeficiente de Silhueta mede o quão semelhante um objeto é ao seu próprio
# cluster (coesão) em comparação com outros clusters (separação).
# A pontuação varia de -1 a 1.
# - Próximo a +1: O ponto está bem encaixado em seu cluster e longe dos outros.
# - Próximo a 0: O ponto está no limite entre dois clusters.
# - Próximo a -1: O ponto provavelmente foi atribuído ao cluster errado.

# Silhueta para K-Means (k=3)
silhouette_kmeans = silhouette_score(data, labels_k3)
print(f"\nCoeficiente de Silhueta para K-Means (k=3): {silhouette_kmeans:.3f}")

# Silhueta para DBSCAN
# O cálculo só é válido se houver mais de 1 cluster.
if n_clusters_dbscan > 1:
    silhouette_dbscan = silhouette_score(data, dbscan_labels)
    print(f"Coeficiente de Silhueta para DBSCAN: {silhouette_dbscan:.3f}")
else:
    print("Não é possível calcular o Coeficiente de Silhueta para DBSCAN (encontrou menos de 2 clusters).")

# --- GERAÇÃO DAS FIGURAS ---

# Figura 1: Agrupamento com K-Means (k=3)
plt.figure(figsize=(10, 7))
plt.scatter(data['RendaMensal'], data['ComprasMensais'], c=labels_k3, cmap='viridis', marker='o', label='Clientes')
plt.scatter(centroids_k3[:, 0], centroids_k3[:, 1], c='red', marker='X', s=200, label='Centróides')
plt.title('Figura 1: Agrupamento de Clientes com K-Means (k=3)')
plt.xlabel('Renda Mensal (mil R$)')
plt.ylabel('Compras Mensais')
plt.legend()
plt.grid(True)
plt.show()

# Figura 2: Método do Cotovelo
plt.figure(figsize=(10, 7))
plt.plot(k_range, inertias, marker='o')
plt.title('Figura 2: Método do Cotovelo para K-Means')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Inércia')
plt.xticks(k_range)
# Destaque visual para o "cotovelo" que, neste caso, parece estar em k=3
plt.axvline(x=3, color='red', linestyle='--', label='Cotovelo (k=3)')
plt.legend()
plt.grid(True)
plt.show()

# Figura 3: Agrupamento com DBSCAN
plt.figure(figsize=(10, 7))
# Mapeia os labels dos clusters para cores. Ruído (-1) será preto.
unique_labels = set(dbscan_labels)
colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        # Cor preta para ruído
        col = [0, 0, 0, 1]

    class_member_mask = (dbscan_labels == k)
    xy = data[class_member_mask]

    # Define a legenda para os pontos
    label_text = f'Cluster {k}' if k != -1 else 'Ruído'
    plt.plot(xy.iloc[:, 0], xy.iloc[:, 1], 'o', markerfacecolor=tuple(col),
             markeredgecolor='k', markersize=7, label=label_text)

plt.title(f'Figura 3: Agrupamento de Clientes com DBSCAN\n(Clusters: {n_clusters_dbscan}, Ruído: {n_noise})')
plt.xlabel('Renda Mensal (mil R$)')
plt.ylabel('Compras Mensais')
plt.legend()
plt.grid(True)
plt.show()