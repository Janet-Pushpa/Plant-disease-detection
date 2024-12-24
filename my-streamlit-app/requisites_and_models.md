# Requisites and Models for Plant Disease Identification App

This document outlines the necessary prerequisites, models, and database setup for the Streamlit-based plant disease identification application.

## Prerequisites

### 1. Programming Language
- Python 3.8+

### 2. Libraries and Frameworks
- **Streamlit:** For creating the user interface.
- **TensorFlow/Keras:** For loading and using the pre-trained plant disease classification model.
- **PyMongo:** For interacting with the MongoDB database.
- **Pillow (PIL):** For image processing.
- **NumPy:** For numerical operations.
- **OpenCV:** For advanced image manipulation (optional).

### 3. Installation

You can install the required Python libraries using pip:

```bash
pip install streamlit tensorflow pymongo pillow numpy opencv-python
```

### 4. Database Setup
- **MongoDB:**
  - Create a MongoDB database (e.g., `plant_disease_db`).
  - Create a collection for storing user data (e.g., `users`).
  - Create a collection for storing prediction history (e.g., `predictions`).
  - Ensure you have the connection string for your MongoDB database.

## Models

### 1. Plant Disease Classification Model
- A pre-trained deep learning model for classifying plant diseases based on images.
- The model should be trained on a dataset similar to PlantVillage.
- The model's input should be an image of a plant leaf.
- The model's output should be the predicted disease class and confidence score.
- The model can be saved in TensorFlow's SavedModel format or as an H5 file.

### 2. (Optional) Model for Severity Assessment
- An additional model to assess the severity of the detected disease.
- This model could provide a severity score or level based on the image.

## Database Schema

### 1. Users Collection
- `user_id` (String, unique)
- `username` (String)
- `password` (String, hashed)
- `email` (String)
- `age` (Integer)
- `registration_date` (Date)
- `login_details` (Object, e.g., last login date/time, IP address)
- `prediction_ids` (Array of Strings, references `predictions.prediction_id`)

### 2. Predictions Collection
- `prediction_id` (String, unique)
- `user_id` (String, references `users.user_id`)
- `image_path` (String)
- `predicted_class` (String)
- `confidence` (Float)
- `severity` (Float, optional)
- `timestamp` (Date)

## Notes

- Ailment history is stored in the Predictions Collection, linked to the user via `user_id`.
- You may need to adjust the database schema based on your specific requirements.
- Consider using environment variables to store sensitive information like database credentials and API keys.
- You can further enhance the application by adding more models or features as needed.
