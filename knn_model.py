import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def run_knn(df):
    st.header("🔍 K-Nearest Neighbors (KNN)")
    
    # Load Data
    st.subheader("1. Load Data")
    st.write(f"**Dataset Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df.head())
    
    # Prepare data
    X = df.drop('Channel', axis=1)
    y = df['Channel']
    
    # Encoding
    le_region = LabelEncoder()
    X['Region'] = le_region.fit_transform(X['Region'])
    
    st.write("**Preprocessed Features:**")
    st.dataframe(X.head())
    
    # Split
    st.subheader("2. Split Data")
    test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random State", value=42, min_value=0)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Training Set", f"{X_train.shape[0]} samples")
    with col2:
        st.metric("Test Set", f"{X_test.shape[0]} samples")
    
    # Scale
    st.subheader("3. Scale Data")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    st.write("**Scaling applied using StandardScaler**")
    st.write("**Scaled Training Data Sample:**")
    st.dataframe(pd.DataFrame(X_train_scaled, columns=X.columns).head())
    
    # Store scaler in session state
    st.session_state['knn_scaler'] = scaler
    st.session_state['knn_X_train_scaled'] = X_train_scaled
    st.session_state['knn_X_test_scaled'] = X_test_scaled
    st.session_state['knn_y_train'] = y_train
    st.session_state['knn_y_test'] = y_test
    st.session_state['knn_feature_names'] = X.columns.tolist()
    
    # Cari K Optimal
    st.subheader("4. Cari K Optimal")
    
    max_k = st.slider("Maximum K to test", 3, 30, 20)
    cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
    
    if st.button("🔍 Find Optimal K"):
        with st.spinner("Searching for optimal K..."):
            k_range = range(1, max_k + 1)
            k_scores = []
            
            for k in k_range:
                knn = KNeighborsClassifier(n_neighbors=k)
                scores = cross_val_score(knn, X_train_scaled, y_train, cv=cv_folds, scoring='accuracy')
                k_scores.append(scores.mean())
            
            optimal_k = k_range[np.argmax(k_scores)]
            optimal_score = max(k_scores)
            
            st.session_state['knn_optimal_k'] = optimal_k
            st.session_state['knn_k_scores'] = k_scores
            st.session_state['knn_k_range'] = list(k_range)
            
            st.success(f"✅ Optimal K found: **{optimal_k}** with CV accuracy: **{optimal_score:.4f}**")
    
    # Visualize K selection
    if 'knn_k_scores' in st.session_state:
        st.write("**K vs Cross-Validation Accuracy:**")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(st.session_state['knn_k_range'], st.session_state['knn_k_scores'], 
                marker='o', linewidth=2, markersize=8)
        optimal_k = st.session_state['knn_optimal_k']
        optimal_idx = st.session_state['knn_k_range'].index(optimal_k)
        optimal_score = st.session_state['knn_k_scores'][optimal_idx]
        
        ax.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal K={optimal_k}')
        ax.scatter([optimal_k], [optimal_score], color='r', s=200, zorder=5)
        
        ax.set_xlabel('K (Number of Neighbors)', fontsize=12)
        ax.set_ylabel('Cross-Validation Accuracy', fontsize=12)
        ax.set_title('Finding Optimal K Value', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        
        # Show K scores table
        k_results_df = pd.DataFrame({
            'K': st.session_state['knn_k_range'],
            'CV Accuracy': st.session_state['knn_k_scores']
        })
        k_results_df['CV Accuracy'] = k_results_df['CV Accuracy'].round(4)
        st.dataframe(k_results_df.style.highlight_max(subset=['CV Accuracy'], color='lightgreen'))
    
    # Evaluasi
    st.subheader("5. Evaluasi")
    
    if 'knn_optimal_k' in st.session_state:
        k_value = st.number_input("K Value (or use optimal)", 
                                  value=st.session_state['knn_optimal_k'], 
                                  min_value=1, max_value=50)
        
        if st.button("🚀 Train & Evaluate KNN Model"):
            with st.spinner("Training KNN model..."):
                # Train model
                knn_model = KNeighborsClassifier(n_neighbors=int(k_value))
                knn_model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = knn_model.predict(X_test_scaled)
                
                # Store in session state
                st.session_state['knn_model'] = knn_model
                st.session_state['knn_y_pred'] = y_pred
                
                st.success("Model trained and evaluated!")
        
        # Show evaluation results
        if 'knn_model' in st.session_state:
            knn_model = st.session_state['knn_model']
            y_test = st.session_state['knn_y_test']
            y_pred = st.session_state['knn_y_pred']
            
            # Accuracy
            accuracy = accuracy_score(y_test, y_pred)
            st.metric("Test Accuracy", f"{accuracy:.4f} ({accuracy*100:.2f}%)")
            
            # Classification Report
            st.write("**Classification Report:**")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df)
            
            # Confusion Matrix
            st.write("**Confusion Matrix:**")
            cm = confusion_matrix(y_test, y_pred)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                        xticklabels=['Horeca (1)', 'Retail (2)'],
                        yticklabels=['Horeca (1)', 'Retail (2)'])
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title('Confusion Matrix')
            st.pyplot(fig)
    
    # Prediksi Baru
    st.subheader("6. Prediksi Baru")
    
    if 'knn_model' in st.session_state and 'knn_scaler' in st.session_state:
        st.write("**Masukkan data baru untuk prediksi:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            region = st.selectbox("Region", [1, 2, 3])
            fresh = st.number_input("Fresh", min_value=0, value=10000)
            milk = st.number_input("Milk", min_value=0, value=5000)
            grocery = st.number_input("Grocery", min_value=0, value=5000)
        
        with col2:
            frozen = st.number_input("Frozen", min_value=0, value=2000)
            detergents_paper = st.number_input("Detergents_Paper", min_value=0, value=2000)
            delicassen = st.number_input("Delicassen", min_value=0, value=1000)
        
        if st.button("🔮 Predict"):
            # Prepare input
            le_region = LabelEncoder()
            le_region.fit(df['Region'])
            
            new_data = pd.DataFrame({
                'Region': [le_region.transform([region])[0]],
                'Fresh': [fresh],
                'Milk': [milk],
                'Grocery': [grocery],
                'Frozen': [frozen],
                'Detergents_Paper': [detergents_paper],
                'Delicassen': [delicassen]
            })
            
            # Scale
            scaler = st.session_state['knn_scaler']
            new_data_scaled = scaler.transform(new_data)
            
            # Predict
            knn_model = st.session_state['knn_model']
            prediction = knn_model.predict(new_data_scaled)[0]
            prediction_proba = knn_model.predict_proba(new_data_scaled)[0]
            
            # Display result
            channel_name = "Horeca" if prediction == 1 else "Retail"
            
            st.success(f"**Prediction: Channel {prediction} ({channel_name})**")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Probability Horeca (1)", f"{prediction_proba[0]:.4f}")
            with col2:
                st.metric("Probability Retail (2)", f"{prediction_proba[1]:.4f}")
            
            # Show input data
            st.write("**Input Data:**")
            st.dataframe(new_data)

