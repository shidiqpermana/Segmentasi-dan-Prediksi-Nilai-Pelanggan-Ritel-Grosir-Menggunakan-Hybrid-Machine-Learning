import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

def run_kmeans(df):
    st.header("🎯 K-Means Clustering")
    
    # Penjelasan Dataset dan Preprocessing
    st.subheader("1. Penjelasan Dataset dan Preprocessing")
    
    st.write("""
    **Dataset Wholesale Customers:**
    - Dataset ini berisi data pembelian grosir dari berbagai pelanggan
    - **Channel**: 1 = Horeca (Hotel/Restaurant/Cafe), 2 = Retail
    - **Region**: 1 = Lisbon, 2 = Oporto, 3 = Other
    - **Features Numerik**: Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen
    """)
    
    st.write(f"**Dataset Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df.head(10))
    
    st.write("**Statistik Deskriptif:**")
    st.dataframe(df.describe())
    
    # Preprocessing
    st.write("**Preprocessing yang dilakukan:**")
    st.write("""
    1. **Menghapus kolom kategorikal** (Channel, Region) untuk clustering
    2. **Standardisasi data** menggunakan StandardScaler untuk memastikan semua fitur memiliki skala yang sama
    3. **Handling missing values** (jika ada)
    """)
    
    # Prepare data for clustering
    X = df[['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']].copy()
    
    # Check for missing values
    if X.isnull().sum().sum() > 0:
        st.warning(f"Found {X.isnull().sum().sum()} missing values. Filling with median.")
        X = X.fillna(X.median())
    else:
        st.success("No missing values found!")
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    st.write("**Data setelah scaling:**")
    st.dataframe(X_scaled_df.head())
    
    # Store in session state
    st.session_state['kmeans_X_scaled'] = X_scaled
    st.session_state['kmeans_X_original'] = X
    st.session_state['kmeans_scaler'] = scaler
    st.session_state['kmeans_df'] = df
    
    # Analisis Grafik Elbow dan pemilihan k
    st.subheader("2. Analisis Grafik Elbow dan Pemilihan K")
    
    max_k = st.slider("Maximum K to test", 2, 10, 8)
    
    if st.button("📊 Generate Elbow Plot"):
        with st.spinner("Calculating elbow curve..."):
            inertias = []
            silhouette_scores = []
            k_range = range(2, max_k + 1)
            
            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X_scaled)
                inertias.append(kmeans.inertia_)
                silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
            
            st.session_state['kmeans_inertias'] = inertias
            st.session_state['kmeans_silhouette'] = silhouette_scores
            st.session_state['kmeans_k_range'] = list(k_range)
    
    if 'kmeans_inertias' in st.session_state:
        # Elbow Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Elbow curve
        axes[0].plot(st.session_state['kmeans_k_range'], st.session_state['kmeans_inertias'], 
                     marker='o', linewidth=2, markersize=8, color='blue')
        axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
        axes[0].set_ylabel('Inertia (Within-cluster SSE)', fontsize=12)
        axes[0].set_title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Silhouette score
        axes[1].plot(st.session_state['kmeans_k_range'], st.session_state['kmeans_silhouette'], 
                     marker='s', linewidth=2, markersize=8, color='green')
        axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
        axes[1].set_ylabel('Silhouette Score', fontsize=12)
        axes[1].set_title('Silhouette Score for Optimal K', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Find optimal k (elbow point approximation)
        k_range = st.session_state['kmeans_k_range']
        inertias = st.session_state['kmeans_inertias']
        
        # Calculate rate of change
        deltas = np.diff(inertias)
        deltas2 = np.diff(deltas)
        optimal_k_elbow = k_range[np.argmax(deltas2) + 1] if len(deltas2) > 0 else k_range[1]
        
        # Best silhouette score
        optimal_k_silhouette = k_range[np.argmax(st.session_state['kmeans_silhouette'])]
        
        st.write("**Analisis Pemilihan K:**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Optimal K (Elbow Method)", optimal_k_elbow)
        with col2:
            st.metric("Optimal K (Silhouette Score)", optimal_k_silhouette)
        
        st.write(f"""
        **Interpretasi:**
        - **Elbow Method**: K = {optimal_k_elbow} menunjukkan titik di mana penurunan inertia mulai melambat
        - **Silhouette Score**: K = {optimal_k_silhouette} memberikan skor siluet tertinggi ({max(st.session_state['kmeans_silhouette']):.4f})
        - Silhouette score mengukur seberapa baik setiap sampel cocok dengan clusternya
        """)
        
        # Table of metrics
        metrics_df = pd.DataFrame({
            'K': k_range,
            'Inertia': [f"{i:.2f}" for i in inertias],
            'Silhouette Score': [f"{s:.4f}" for s in st.session_state['kmeans_silhouette']]
        })
        st.dataframe(metrics_df)
    
    # Visualisasi PCA Cluster
    st.subheader("3. Visualisasi PCA Cluster")
    
    if 'kmeans_X_scaled' in st.session_state:
        n_clusters = st.number_input("Number of Clusters (K)", min_value=2, max_value=10, value=3)
        
        if st.button("🎨 Generate Clusters"):
            with st.spinner("Clustering data..."):
                X_scaled = st.session_state['kmeans_X_scaled']
                
                # K-Means clustering
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(X_scaled)
                
                # PCA for visualization
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X_scaled)
                
                # Store in session state
                st.session_state['kmeans_model'] = kmeans
                st.session_state['kmeans_clusters'] = clusters
                st.session_state['kmeans_X_pca'] = X_pca
                st.session_state['kmeans_n_clusters'] = n_clusters
                st.session_state['kmeans_pca'] = pca
                
                st.success(f"Clustering completed with {n_clusters} clusters!")
        
        if 'kmeans_clusters' in st.session_state:
            clusters = st.session_state['kmeans_clusters']
            X_pca = st.session_state['kmeans_X_pca']
            pca = st.session_state['kmeans_pca']
            
            # PCA Visualization
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # Cluster visualization
            scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, 
                                     cmap='viridis', alpha=0.6, s=50)
            axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
            axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
            axes[0].set_title('K-Means Clustering (PCA Visualization)', fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=axes[0], label='Cluster')
            
            # Cluster centers in PCA space
            cluster_centers_pca = pca.transform(st.session_state['kmeans_model'].cluster_centers_)
            axes[0].scatter(cluster_centers_pca[:, 0], cluster_centers_pca[:, 1], 
                           c='red', marker='x', s=200, linewidths=3, label='Centroids')
            axes[0].legend()
            
            # PCA components
            pca_components_df = pd.DataFrame(
                pca.components_.T,
                columns=['PC1', 'PC2'],
                index=X.columns
            )
            
            axes[1].barh(range(len(pca_components_df)), pca_components_df['PC1'], 
                        label='PC1', alpha=0.7)
            axes[1].barh(range(len(pca_components_df)), pca_components_df['PC2'], 
                        left=pca_components_df['PC1'], label='PC2', alpha=0.7)
            axes[1].set_yticks(range(len(pca_components_df)))
            axes[1].set_yticklabels(pca_components_df.index)
            axes[1].set_xlabel('Component Loading', fontsize=12)
            axes[1].set_title('PCA Component Loadings', fontsize=14, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.write(f"**PCA Explained Variance:**")
            st.write(f"- PC1: {pca.explained_variance_ratio_[0]:.2%}")
            st.write(f"- PC2: {pca.explained_variance_ratio_[1]:.2%}")
            st.write(f"- Total: {(pca.explained_variance_ratio_[0] + pca.explained_variance_ratio_[1]):.2%}")
    
    # Tabel Profiling Cluster dan Interpretasi Bisnis
    st.subheader("4. Tabel Profiling Cluster dan Interpretasi Bisnis")
    
    if 'kmeans_clusters' in st.session_state:
        df_clustered = st.session_state['kmeans_df'].copy()
        df_clustered['Cluster'] = st.session_state['kmeans_clusters']
        X_original = st.session_state['kmeans_X_original']
        
        # Cluster profiling
        cluster_profiles = []
        
        for cluster_id in range(st.session_state['kmeans_n_clusters']):
            cluster_data = X_original[df_clustered['Cluster'] == cluster_id]
            cluster_size = len(cluster_data)
            
            profile = {
                'Cluster': cluster_id,
                'Size': cluster_size,
                'Percentage': f"{(cluster_size / len(df_clustered) * 100):.2f}%"
            }
            
            # Mean values for each feature
            for col in X_original.columns:
                profile[f'{col}_Mean'] = cluster_data[col].mean()
            
            cluster_profiles.append(profile)
        
        profile_df = pd.DataFrame(cluster_profiles)
        
        st.write("**Cluster Profiling Table:**")
        st.dataframe(profile_df.style.background_gradient(subset=['Size'], cmap='YlOrRd'))
        
        # Detailed statistics per cluster
        st.write("**Detailed Statistics per Cluster:**")
        
        for cluster_id in range(st.session_state['kmeans_n_clusters']):
            with st.expander(f"Cluster {cluster_id} Details"):
                cluster_data = X_original[df_clustered['Cluster'] == cluster_id]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Cluster Size", len(cluster_data))
                    st.metric("Percentage", f"{(len(cluster_data) / len(df_clustered) * 100):.2f}%")
                
                with col2:
                    st.write("**Mean Values:**")
                    mean_values = cluster_data.mean()
                    for feature, value in mean_values.items():
                        st.write(f"- {feature}: {value:,.0f}")
                
                st.write("**Distribution:**")
                fig, ax = plt.subplots(figsize=(10, 6))
                mean_values.plot(kind='bar', ax=ax, color='steelblue')
                ax.set_title(f'Cluster {cluster_id} - Average Purchase Amounts')
                ax.set_ylabel('Average Amount')
                ax.set_xlabel('Product Category')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(fig)
        
        # Interpretasi Bisnis
        st.write("**Interpretasi Bisnis:**")
        
        interpretations = []
        for cluster_id in range(st.session_state['kmeans_n_clusters']):
            cluster_data = X_original[df_clustered['Cluster'] == cluster_id]
            mean_values = cluster_data.mean()
            
            # Identify dominant features
            sorted_features = mean_values.sort_values(ascending=False)
            top_features = sorted_features.head(3).index.tolist()
            
            interpretation = {
                'Cluster': cluster_id,
                'Size': len(cluster_data),
                'Top Products': ', '.join(top_features),
                'Characteristics': f"High purchase in {top_features[0]}, {top_features[1]}, {top_features[2]}"
            }
            
            interpretations.append(interpretation)
        
        interpretation_df = pd.DataFrame(interpretations)
        st.dataframe(interpretation_df)
    
    # Rekomendasi Strategi untuk setiap segmen
    st.subheader("5. Rekomendasi Strategi untuk Setiap Segmen")
    
    if 'kmeans_clusters' in st.session_state:
        df_clustered = st.session_state['kmeans_df'].copy()
        df_clustered['Cluster'] = st.session_state['kmeans_clusters']
        X_original = st.session_state['kmeans_X_original']
        
        for cluster_id in range(st.session_state['kmeans_n_clusters']):
            cluster_data = X_original[df_clustered['Cluster'] == cluster_id]
            mean_values = cluster_data.mean()
            total_mean = mean_values.sum()
            
            # Calculate percentages
            percentages = (mean_values / total_mean * 100).sort_values(ascending=False)
            
            with st.expander(f"📋 Rekomendasi Strategi untuk Cluster {cluster_id}"):
                st.write(f"**Ukuran Segmen:** {len(cluster_data)} pelanggan ({(len(cluster_data)/len(df_clustered)*100):.2f}%)")
                
                st.write("**Karakteristik Segmen:**")
                for i, (feature, pct) in enumerate(percentages.head(3).items(), 1):
                    st.write(f"{i}. {feature}: {pct:.1f}% dari total pembelian")
                
                st.write("**Rekomendasi Strategi:**")
                
                # Generate recommendations based on cluster characteristics
                top_product = percentages.index[0]
                second_product = percentages.index[1] if len(percentages) > 1 else None
                
                recommendations = []
                
                if mean_values.max() > mean_values.median() * 1.5:
                    recommendations.append(f"✅ **Fokus pada {top_product}**: Segmen ini menunjukkan minat tinggi pada {top_product}. Tawarkan produk premium atau bundling khusus.")
                
                if len(cluster_data) > len(df_clustered) / st.session_state['kmeans_n_clusters'] * 1.2:
                    recommendations.append("✅ **Segmen Besar**: Karena ukuran segmen yang besar, pertimbangkan program loyalitas khusus untuk meningkatkan retensi.")
                
                if mean_values.sum() > X_original.sum().sum() / len(df_clustered):
                    recommendations.append("✅ **High-Value Customers**: Pelanggan dengan nilai pembelian tinggi. Berikan layanan prioritas dan penawaran eksklusif.")
                else:
                    recommendations.append("✅ **Growth Potential**: Pelanggan dengan potensi pertumbuhan. Fokus pada upselling dan cross-selling.")
                
                if second_product:
                    recommendations.append(f"✅ **Cross-Selling Opportunity**: Kombinasikan {top_product} dengan {second_product} untuk meningkatkan nilai transaksi.")
                
                recommendations.append("✅ **Personalized Marketing**: Gunakan karakteristik segmen untuk kampanye pemasaran yang lebih terpersonalisasi.")
                
                for rec in recommendations:
                    st.markdown(rec)
                
                # Channel distribution in cluster
                cluster_channels = df_clustered[df_clustered['Cluster'] == cluster_id]['Channel'].value_counts()
                st.write("**Distribusi Channel dalam Cluster:**")
                col1, col2 = st.columns(2)
                with col1:
                    if 1 in cluster_channels.index:
                        st.metric("Horeca (1)", f"{cluster_channels[1]} ({cluster_channels[1]/len(cluster_data)*100:.1f}%)")
                with col2:
                    if 2 in cluster_channels.index:
                        st.metric("Retail (2)", f"{cluster_channels[2]} ({cluster_channels[2]/len(cluster_data)*100:.1f}%)")

