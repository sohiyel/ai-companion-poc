"""Database module for AI Companion."""

from .database import DatabaseManager, get_db
from .models import Base, FactHistory, UserFact

__all__ = ["Base", "UserFact", "FactHistory", "DatabaseManager", "get_db"]
