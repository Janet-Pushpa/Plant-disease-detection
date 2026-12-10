import numpy as np
from PIL import Image
import os
import joblib
from typing import Tuple, Dict, List, Optional

class ModelManager:
    def __init__(self):
        self.model = None
        self.class_names = []
        self.load_model()
        
    def load_model(self, model_path: Optional[str] = None):
        """Load the trained model and class names."""
        try:
            # Default to the model in the models directory if no path is provided
            if model_path is None:
                # Get the directory of this file and navigate to models
                current_dir = os.path.dirname(os.path.abspath(__file__))
                # Go up two levels: utils -> src -> root, then into models
                models_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)), 'models')
                model_path = os.path.join(models_dir, 'plant_disease_model.joblib')
            
            self.model = joblib.load(model_path)
            
            # Load class names from a text file (assuming one class name per line)
            class_names_path = os.path.join(os.path.dirname(model_path), 'class_names.txt')
            if os.path.exists(class_names_path):
                with open(class_names_path, 'r') as f:
                    self.class_names = [line.strip() for line in f.readlines()]
            
            print("Model and class names loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            # Load dummy class names for testing
            self.class_names = ['Early Blight', 'Late Blight', 'Healthy']
    
    def preprocess_image(self, image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """Preprocess an image for model prediction."""
        # Resize image
        image = image.resize(target_size)
        
        # Convert to array and normalize
        img_array = np.array(image)
        img_array = img_array.astype('float32') / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict_disease(self, image: Image.Image) -> Tuple[str, float, Dict]:
        """
        Predict the disease class for an image.
        Returns: (predicted_class, confidence, all_probabilities)
        """
        try:
            # Preprocess the image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(processed_image)
            
            # Get the predicted class index and confidence
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            
            # Get all class probabilities
            class_probabilities = {
                self.class_names[i]: float(prob)
                for i, prob in enumerate(predictions[0])
            }
            
            # Get the predicted class name
            predicted_class = self.class_names[predicted_class_idx]
            
            return predicted_class, confidence, class_probabilities
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            # Return dummy values for testing
            return "Unknown", 0.0, {}
    
    def get_disease_info(self, disease_name: str) -> Dict:
        """
        Get information about a specific disease.
        This could be expanded to load from a database or external API.
        """
        # Placeholder disease information
        disease_info = {
            'Early Blight': {
                'symptoms': [
                    'Dark brown spots with concentric rings',
                    'Yellowing of leaves around spots',
                    'Spots appear on older leaves first'
                ],
                'causes': [
                    'Alternaria solani fungus',
                    'Warm, humid conditions',
                    'Poor air circulation'
                ],
                'treatments': [
                    'Remove infected leaves',
                    'Apply fungicide',
                    'Improve air circulation',
                    'Water at base of plant'
                ],
                'prevention': [
                    'Crop rotation',
                    'Proper plant spacing',
                    'Regular inspection'
                ]
            },
            'Late Blight': {
                'symptoms': [
                    'Dark water-soaked spots',
                    'White fuzzy growth on undersides',
                    'Rapid spread in wet conditions'
                ],
                'causes': [
                    'Phytophthora infestans fungus',
                    'Cool, wet conditions',
                    'Poor drainage'
                ],
                'treatments': [
                    'Remove infected plants',
                    'Apply copper-based fungicide',
                    'Improve drainage'
                ],
                'prevention': [
                    'Use resistant varieties',
                    'Proper plant spacing',
                    'Avoid overhead watering'
                ]
            },
            'Healthy': {
                'characteristics': [
                    'Vibrant green color',
                    'No spots or lesions',
                    'Normal growth pattern'
                ],
                'maintenance': [
                    'Regular watering',
                    'Proper fertilization',
                    'Good air circulation'
                ]
            }
        }
        
        return disease_info.get(disease_name, {})
    
    def get_model_performance(self) -> Dict:
        """
        Get model performance metrics.
        This could be expanded to load actual metrics from training history.
        """
        # Placeholder performance metrics
        return {
            'accuracy': 0.95,
            'precision': 0.94,
            'recall': 0.93,
            'f1_score': 0.93,
            'training_history': {
                'accuracy': [0.7, 0.85, 0.9, 0.95],
                'val_accuracy': [0.65, 0.8, 0.85, 0.9],
                'loss': [0.6, 0.4, 0.2, 0.1],
                'val_loss': [0.7, 0.5, 0.3, 0.2]
            }
        }
