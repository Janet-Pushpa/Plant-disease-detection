from pymongo import MongoClient
from datetime import datetime
import hashlib
import os
from typing import Dict, List, Optional

class DatabaseManager:
    def __init__(self):
        # Get MongoDB connection string from environment variable
        connection_string = os.getenv('MONGODB_URI', 'mongodb://localhost:27017/')
        try:
            self.client = MongoClient(connection_string, serverSelectionTimeoutMS=5000)
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client['plant_disease_db']
            self.connected = True
        except Exception as e:
            print(f"Warning: MongoDB connection failed ({e}). Running in offline mode.")
            self.client = None
            self.db = None
            self.connected = False
            self.local_users = {}  # Fallback in-memory storage
        
    def _hash_password(self, password: str) -> str:
        """Hash a password using SHA-256."""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def create_user(self, username: str, password: str, email: str, age: int) -> bool:
        """Create a new user in the database."""
        try:
            # Check if username already exists
            if self.db.users.find_one({'username': username}):
                return False
            
            user_data = {
                'username': username,
                'password': self._hash_password(password),
                'email': email,
                'age': age,
                'registration_date': datetime.now(),
                'login_details': {
                    'last_login': None,
                    'login_count': 0
                },
                'prediction_ids': []
            }
            
            self.db.users.insert_one(user_data)
            return True
        except Exception as e:
            print(f"Error creating user: {e}")
            return False
    
    def verify_user(self, username: str, password: str) -> Optional[Dict]:
        """Verify user credentials and update login details."""
        try:
            user = self.db.users.find_one({
                'username': username,
                'password': self._hash_password(password)
            })
            
            if user:
                # Update login details
                self.db.users.update_one(
                    {'_id': user['_id']},
                    {
                        '$set': {'login_details.last_login': datetime.now()},
                        '$inc': {'login_details.login_count': 1}
                    }
                )
                return user
            return None
        except Exception as e:
            print(f"Error verifying user: {e}")
            return None
    
    def store_prediction(self, user_id: str, image_path: str, predicted_class: str,
                        confidence: float, severity: Optional[float] = None) -> Optional[str]:
        """Store a prediction result in the database."""
        try:
            prediction_data = {
                'user_id': user_id,
                'image_path': image_path,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'severity': severity,
                'timestamp': datetime.now()
            }
            
            result = self.db.predictions.insert_one(prediction_data)
            prediction_id = str(result.inserted_id)
            
            # Add prediction ID to user's prediction_ids array
            self.db.users.update_one(
                {'_id': user_id},
                {'$push': {'prediction_ids': prediction_id}}
            )
            
            return prediction_id
        except Exception as e:
            print(f"Error storing prediction: {e}")
            return None
    
    def get_prediction_history(self, user_id: str, 
                             sort_by: str = 'timestamp',
                             sort_order: int = -1,
                             limit: int = 10) -> List[Dict]:
        """Retrieve prediction history for a user with sorting options."""
        try:
            predictions = list(self.db.predictions.find(
                {'user_id': user_id}
            ).sort(sort_by, sort_order).limit(limit))
            return predictions
        except Exception as e:
            print(f"Error retrieving prediction history: {e}")
            return []
    
    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """Retrieve user profile information."""
        try:
            user = self.db.users.find_one({'_id': user_id})
            if user:
                # Remove sensitive information
                user.pop('password', None)
            return user
        except Exception as e:
            print(f"Error retrieving user profile: {e}")
            return None
    
    def update_user_profile(self, user_id: str, update_data: Dict) -> bool:
        """Update user profile information."""
        try:
            # Don't allow updating username or password through this method
            update_data.pop('username', None)
            update_data.pop('password', None)
            
            self.db.users.update_one(
                {'_id': user_id},
                {'$set': update_data}
            )
            return True
        except Exception as e:
            print(f"Error updating user profile: {e}")
            return False
    
    def close(self):
        """Close the database connection."""
        self.client.close()
