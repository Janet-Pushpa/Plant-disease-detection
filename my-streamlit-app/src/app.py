import streamlit as st
from PIL import Image
import numpy as np
import time
import pandas as pd
import plotly.graph_objects as go
from utils.database import DatabaseManager
from utils.model import ModelManager

# Initialize session state
if 'user' not in st.session_state:
    st.session_state.user = None
if 'db' not in st.session_state:
    st.session_state.db = DatabaseManager()
if 'model' not in st.session_state:
    st.session_state.model = ModelManager()

# --- UI/UX Enhancements ---
st.set_page_config(page_title="Plant Disease Identifier", page_icon=":herb:", layout="wide")

# --- Styling ---
st.markdown(
    """
    <style>
    .reportview-container {
        background: #90EE90;
    }
    .sidebar .sidebar-content {
        background: #006400;
        color: white;
    }
    .Widget>label {
        color: #006400;
        font-weight: bold;
    }
    [data-testid="stFormSubmitButton"] {
        background: #006400;
        color: white;
    }
    .stProgress > div > div {
        background-color: #006400;
    }
    </style>
    """,
    unsafe_allow_html=True
)

def plot_confidence_chart(probabilities):
    """Create a bar chart for prediction probabilities."""
    fig = go.Figure(data=[
        go.Bar(
            x=list(probabilities.values()),
            y=list(probabilities.keys()),
            orientation='h',
            marker_color='#006400'
        )
    ])
    fig.update_layout(
        title="Prediction Confidence by Class",
        xaxis_title="Confidence",
        yaxis_title="Class",
        height=300
    )
    return fig

def display_disease_info(disease_name):
    """Display detailed information about a disease."""
    info = st.session_state.model.get_disease_info(disease_name)
    
    if info:
        for category, items in info.items():
            with st.expander(f"{category.title()}"):
                for item in items:
                    st.write(f"• {item}")

def display_model_performance():
    """Display model performance metrics."""
    metrics = st.session_state.model.get_model_performance()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['precision']:.2%}")
    col3.metric("Recall", f"{metrics['recall']:.2%}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.2%}")
    
    history = metrics['training_history']
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history['accuracy'], name="Training Accuracy"))
    fig.add_trace(go.Scatter(y=history['val_accuracy'], name="Validation Accuracy"))
    fig.update_layout(title="Training History", xaxis_title="Epoch", yaxis_title="Accuracy")
    st.plotly_chart(fig)

def load_image(image_file):
    """Load and return an image."""
    return Image.open(image_file)

def main():
    st.title("Plant Disease Identification App")

    # --- Sidebar ---
    with st.sidebar:
        st.header("Menu")
        
        if st.session_state.user:
            menu = ["Home", "Image Upload", "Prediction History", "Model Performance"]
            st.write(f"Welcome, {st.session_state.user['username']}!")
            if st.button("Logout"):
                st.session_state.user = None
                st.experimental_rerun()
        else:
            menu = ["Home", "Login", "Register"]
            
        choice = st.radio("", menu)

    # --- Main Content ---
    if choice == "Home":
        st.subheader("Welcome to the Plant Disease Identification App")
        st.write("Upload an image of a plant leaf, and we'll predict the disease.")
        st.write("This app uses a deep learning model to classify plant diseases.")

        # --- Sample Images ---
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image("PlantVillage/Potato___Early_blight/0a3f9559-7563-4385-8542-d97455550447___RS_Early.B 8463.JPG", 
                    caption="Early Blight", use_column_width=True)
        with col2:
            st.image("PlantVillage/Potato___Late_blight/0a47e55a-5557-4b45-b54f-591a5e990408___RS_LB 4869.JPG", 
                    caption="Late Blight", use_column_width=True)
        with col3:
            st.image("PlantVillage/Potato___healthy/0a0dbf1f-1129-4539-b23e-989449570539___RS_HL 0189.JPG", 
                    caption="Healthy", use_column_width=True)

    elif choice == "Login":
        st.subheader("Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Login"):
            user = st.session_state.db.verify_user(username, password)
            if user:
                st.session_state.user = user
                st.success("Login successful!")
                time.sleep(1)
                st.experimental_rerun()
            else:
                st.error("Invalid username or password")

    elif choice == "Register":
        st.subheader("Register New User")
        with st.form("registration_form"):
            new_username = st.text_input("Username")
            new_password = st.text_input("Password", type="password")
            email = st.text_input("Email")
            age = st.number_input("Age", min_value=0, max_value=120, step=1)

            if st.form_submit_button("Register"):
                if st.session_state.db.create_user(new_username, new_password, email, age):
                    st.success("Registration successful! Please login.")
                else:
                    st.error("Username already exists or registration failed")

    elif choice == "Image Upload" and st.session_state.user:
        st.subheader("Upload an image of a plant leaf for disease prediction")
        image_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

        if image_file:
            image = load_image(image_file)
            
            with st.expander("Image Preview", expanded=True):
                st.image(image, caption="Uploaded Image", use_column_width=True)

            if st.button("Predict"):
                with st.spinner("Analyzing image..."):
                    predicted_class, confidence, probabilities = st.session_state.model.predict_disease(image)
                
                # Store prediction in database
                st.session_state.db.store_prediction(
                    st.session_state.user['_id'],
                    image_file.name,
                    predicted_class,
                    confidence
                )
                
                # Display results
                st.success(f"Predicted Disease: {predicted_class}")
                st.info(f"Confidence: {confidence:.2%}")
                
                # Display confidence chart
                st.plotly_chart(plot_confidence_chart(probabilities))
                
                # Display disease information
                st.subheader("Disease Information")
                display_disease_info(predicted_class)
                
                # Feedback
                feedback = st.radio("Was this prediction helpful?", ("Yes", "No"))
                if feedback == "No":
                    st.text_input("Please provide feedback (optional)")

    elif choice == "Prediction History" and st.session_state.user:
        st.subheader("Prediction History")
        
        # Sorting options
        col1, col2 = st.columns(2)
        sort_by = col1.selectbox("Sort by", ["timestamp", "confidence"])
        sort_order = col2.selectbox("Order", ["Newest First", "Oldest First"])
        
        # Get prediction history
        predictions = st.session_state.db.get_prediction_history(
            st.session_state.user['_id'],
            sort_by=sort_by,
            sort_order=-1 if sort_order == "Newest First" else 1
        )
        
        # Display predictions
        if predictions:
            df = pd.DataFrame(predictions)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['confidence'] = df['confidence'].apply(lambda x: f"{x:.2%}")
            st.dataframe(df[['timestamp', 'predicted_class', 'confidence']])
        else:
            st.info("No predictions yet")

    elif choice == "Model Performance" and st.session_state.user:
        st.subheader("Model Performance Metrics")
        display_model_performance()

if __name__ == "__main__":
    main()
