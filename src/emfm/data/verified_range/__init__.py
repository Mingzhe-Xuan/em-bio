"""Optional read-only, part-hash-verified views of versioned remote assets."""
from .reader import VerifiedRangeReader, validate_manifest

__all__ = ['VerifiedRangeReader', 'validate_manifest']
