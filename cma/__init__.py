"""Final CMA implementations, isolated from historical experiment imports."""
from pathlib import Path
import sys

# Support both an editable installation and running from this source checkout.
_src = Path(__file__).resolve().parents[1] / 'src'
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

def __getattr__(name):
    if name == 'BinaryDescriptorAdapter':
        from .centermamba import BinaryDescriptorAdapter
        return BinaryDescriptorAdapter
    if name == 'FinalD3BinaryAdapter':
        from .cross_arch import FinalD3BinaryAdapter
        return FinalD3BinaryAdapter
    raise AttributeError(name)

__all__ = ['BinaryDescriptorAdapter', 'FinalD3BinaryAdapter']
