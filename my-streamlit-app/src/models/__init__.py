# File: /my-streamlit-app/my-streamlit-app/src/models/__init__.py

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any

@dataclass
class User:
    id: str
    username: str
    email: str
    created_at: datetime
    last_login: datetime
    preferences: Dict[str, Any]

@dataclass
class DataSource:
    id: str
    name: str
    type: str
    connection_string: str
    last_sync: datetime
    status: str

@dataclass
class Dashboard:
    id: str
    title: str
    description: str
    created_by: str
    created_at: datetime
    last_modified: datetime
    components: List[Dict[str, Any]]
    layout: Dict[str, Any]

@dataclass
class Visualization:
    id: str
    type: str
    data_source: str
    configuration: Dict[str, Any]
    filters: List[Dict[str, Any]]
    update_frequency: str

@dataclass
class Alert:
    id: str
    name: str
    condition: str
    threshold: float
    notification_method: str
    status: str
    last_triggered: Optional[datetime]

# Export all models
__all__ = ['User', 'DataSource', 'Dashboard', 'Visualization', 'Alert']

# This file is intentionally left blank.
