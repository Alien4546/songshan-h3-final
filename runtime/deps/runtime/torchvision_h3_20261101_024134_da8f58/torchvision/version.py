__version__ = '0.24.0'
git_version = 'f0277affc71d660ea9d2db4dc0619e66ccec90ad'
from torchvision.extension import _check_cuda_version
if _check_cuda_version() > 0:
    cuda = _check_cuda_version()
