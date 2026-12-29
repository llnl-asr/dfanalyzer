import sys


def _in_jupyter() -> bool:
    ipython = sys.modules.get("IPython")  # loaded already when this runs in a notebook
    if ipython is None:
        return False
    return type(ipython.get_ipython()).__name__ == "ZMQInteractiveShell"


IN_JUPYTER = _in_jupyter()
