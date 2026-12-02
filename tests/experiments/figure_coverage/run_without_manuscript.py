"""Run a real renderer while rejecting manuscript file access and API imports.

Usage: python run_without_manuscript.py module.name [module arguments ...]
The audit hook is installed before importing the requested module.
"""

import os
import runpy
import sys


class RejectPaperAPI:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "paper_api" or fullname.startswith("paper_api."):
            raise RuntimeError("renderer attempted a paper_api import")
        return None


def deny_manuscript(event, arguments):
    if event == "import" and (arguments[0] == "paper_api" or arguments[0].startswith("paper_api.")):
        raise RuntimeError("renderer attempted a paper_api import")
    if event in ("open", "os.listdir", "os.scandir") and arguments:
        path = arguments[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            normalized = os.fsdecode(path).replace("\\", "/").lower()
            if "extended-hk-model-paper" in normalized.split("/"):
                raise RuntimeError(f"renderer attempted manuscript file access: {normalized}")


if __name__ == "__main__":
    module = sys.argv.pop(1)
    sys.argv[0] = module
    sys.path.insert(0, os.getcwd())
    sys.addaudithook(deny_manuscript)
    sys.meta_path.insert(0, RejectPaperAPI())
    runpy.run_module(module, run_name="__main__", alter_sys=True)
