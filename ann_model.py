import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

def run_ann(df):
    st.header("🧠 Artificial Neural Network (ANN)")
    
    # 1. Load Data & EDA Singkat
    st.subheader("1. Load Data & EDA Singkat")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    
    st.write("**Dataset Info:**")
    st.dataframe(df.describe())
    
    st.write("**Data Types:**")
    st.write(df.dtypes)
    
    # Visualisasi distribusi
    st.write("**Feature Distributions:**")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    numeric_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
    for idx, col in enumerate(numeric_cols):
        axes[idx].hist(df[col], bins=30, edgecolor='black')
        axes[idx].set_title(f'{col} Distribution')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
    
    axes[6].bar(df['Channel'].value_counts().index, df['Channel'].value_counts().values)
    axes[6].set_title('Channel Distribution')
    axes[6].set_xlabel('Channel')
    axes[6].set_ylabel('Count')
    
    axes[7].bar(df['Region'].value_counts().index, df['Region'].value_counts().values)
    axes[7].set_title('Region Distribution')
    axes[7].set_xlabel('Region')
    axes[7].set_ylabel('Count')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # 2. Preprocessing (Encoding & Scaling)
    st.subheader("2. Preprocessing (Encoding & Scaling)")
    
    # Create target variable (using Channel as target for classification)
    st.write("**Target Variable:** Channel (1 = Horeca, 2 = Retail)")
    
    # Prepare features and target
    X = df.drop('Channel', axis=1)
    y = df['Channel']
    
    # Encoding categorical variables
    le_region = LabelEncoder()
    X['Region'] = le_region.fit_transform(X['Region'])
    
    st.write("**Preprocessed Features:**")
    st.dataframe(X.head())
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    st.write("**After Scaling:**")
    st.dataframe(X_scaled_df.head())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    st.write(f"**Train set:** {X_train.shape[0]} samples")
    st.write(f"**Test set:** {X_test.shape[0]} samples")
    
    # 3. Definisi Model (Arsitektur)
    st.subheader("3. Definisi Model (Arsitektur)")
    
    # Model parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        hidden_layers = st.slider("Number of Hidden Layers", 1, 3, 2)
    with col2:
        neurons_layer1 = st.slider("Neurons in Layer 1", 32, 256, 64)
    with col3:
        neurons_layer2 = st.slider("Neurons in Layer 2", 16, 128, 32)
    
    learning_rate = st.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001)
    epochs = st.slider("Epochs", 10, 100, 50)
    batch_size = st.slider("Batch Size", 16, 128, 32)
    
    # Build model
    model = keras.Sequential()
    
    # Input layer
    model.add(layers.Dense(neurons_layer1, activation='relu', input_shape=(X_train.shape[1],)))
    model.add(layers.Dropout(0.3))
    
    # Hidden layers
    if hidden_layers >= 2:
        model.add(layers.Dense(neurons_layer2, activation='relu'))
        model.add(layers.Dropout(0.3))
    
    if hidden_layers >= 3:
        model.add(layers.Dense(neurons_layer2 // 2, activation='relu'))
        model.add(layers.Dropout(0.2))
    
    # Output layer (binary classification)
    model.add(layers.Dense(1, activation='sigmoid'))
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    st.write("**Model Architecture:**")
    model.summary(print_fn=lambda x: st.text(x))
    
    # 4. Training Process
    st.subheader("4. Training Process")
    
    if st.button("🚀 Train Model"):
        with st.spinner("Training model..."):
            # Train model
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                verbose=0
            )
            
            st.success("Training completed!")
            
            # Store in session state
            st.session_state['ann_history'] = history
            st.session_state['ann_model'] = model
            st.session_state['ann_X_test'] = X_test
            st.session_state['ann_y_test'] = y_test
    
    # 5. Visualisasi Grafik (Loss/Accuracy)
    if 'ann_history' in st.session_state:
        st.subheader("5. Visualisasi Grafik (Loss/Accuracy)")
        
        history = st.session_state['ann_history']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        axes[0].plot(history.history['loss'], label='Training Loss', marker='o')
        axes[0].plot(history.history['val_loss'], label='Validation Loss', marker='s')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(history.history['accuracy'], label='Training Accuracy', marker='o')
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # 6. Evaluasi Akhir
        st.subheader("6. Evaluasi Akhir")
        
        model = st.session_state['ann_model']
        X_test = st.session_state['ann_X_test']
        y_test = st.session_state['ann_y_test']
        
        # Predictions
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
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
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Horeca (1)', 'Retail (2)'],
                    yticklabels=['Horeca (1)', 'Retail (2)'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
        
        # Feature importance (using weights from first layer)
        st.write("**Feature Importance (from first layer weights):**")
        first_layer_weights = model.layers[0].get_weights()[0]
        feature_importance = np.abs(first_layer_weights).mean(axis=1)
        
        importance_df = pd.DataFrame({
            'Feature': X.columns,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=importance_df, x='Importance', y='Feature', ax=ax)
        ax.set_title('Feature Importance')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.dataframe(importance_df)

