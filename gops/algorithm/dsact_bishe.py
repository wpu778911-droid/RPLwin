from gops.algorithm.dsact import ApproxContainer, DSACT


class DSACTBishe(DSACT):
    """Dedicated algorithm id for the RPL thesis multi-path experiment.

    The implementation intentionally reuses the current DSACT logic while
    keeping the experiment isolated from the original `DSACT` algorithm id.
    """


__all__ = ["ApproxContainer", "DSACTBishe"]
