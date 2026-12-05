"""Small SFTP staging receipt contract; no data or network operations."""
import re


def staging_name(sha256):
    if not isinstance(sha256,str) or not re.fullmatch('[0-9a-f]{64}',sha256):raise ValueError('Exact lowercase full source SHA-256 required')
    return 'cells.h5ad.sftp-'+sha256[:16]+'.part'


def validate_stage(receipt,asset,expected_sha256):
    name=staging_name(expected_sha256)
    if receipt.get('asset')!=asset or receipt.get('source_sha256')!=expected_sha256 or receipt.get('source_size')!=asset['size']:
        raise ValueError('Exact source asset identity, complete source SHA and size required')
    if receipt.get('transport')!='sftp' or receipt.get('complete') is not True or receipt.get('uploaded_bytes')!=asset['size'] or receipt.get('remote_temp_basename')!=name:
        raise ValueError('Complete exact binary SFTP temporary artifact required')
    return name
