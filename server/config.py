"""Server settings from the environment: JADE_<NAME>, else the deprecated MINILLM_<NAME>.

The MINILLM_* names are accepted for one release (a warning is logged the first time each one is used) so that an
old unit file or shell profile keeps working across the rename; docs/ENV.md lists every setting."""
import logging
import os

log = logging.getLogger("jade")
_warned = set()


def env(name, default=None):
    """The value of JADE_<name>, else of MINILLM_<name> (deprecated), else default."""
    v = os.environ.get("JADE_" + name)
    if v is not None:
        return v
    v = os.environ.get("MINILLM_" + name)
    if v is not None:
        if name not in _warned:
            _warned.add(name)
            log.warning("MINILLM_%s is deprecated, use JADE_%s", name, name)
        return v
    return default
