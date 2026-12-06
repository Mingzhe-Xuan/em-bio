"""Descriptive integrity checks for author-supplied lineage catalogs."""
from .audit import audit_catalog

__all__ = ['audit_catalog']
