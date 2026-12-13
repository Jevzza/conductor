"""Goes next to the bundled python.exe. Conductor's Python uses only its own packages: without this it also saw the ones
the player installed for their own Python 3.13, and the first-start pip removed those to put its versions in."""
import os
import site
import sys

os.environ["PYTHONNOUSERSITE"] = "1"            # for the Pythons it starts
_own = os.path.normcase(os.path.dirname(os.path.abspath(sys.executable)))
_app = os.path.normcase(os.path.abspath(os.path.join(_own, "..", "..", "app")))
sys.path[:] = [p for p in sys.path if not p or os.path.normcase(os.path.abspath(p)).startswith((_own, _app))
               or "site-packages" not in os.path.normcase(p)]
site.ENABLE_USER_SITE = False
