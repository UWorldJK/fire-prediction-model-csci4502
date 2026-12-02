# custom error raised when aws credentials are missing, expired, or for the wrong account
class LakehouseAuthError(RuntimeError):
    """AWS credentials are missing, expired, or point at the wrong account."""
