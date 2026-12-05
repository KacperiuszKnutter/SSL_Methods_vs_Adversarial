from project.src.robustness.attacks.base import Attack, MinNormAttack, Restarts
from project.src.robustness.attacks.cw import CarliniWagnerL2
from project.src.robustness.attacks.deepfool import DeepFool
from project.src.robustness.attacks.feature import CosinePGD, FeaturePGD, SVDTailPGD, SVDTopPGD
from project.src.robustness.attacks.fgsm import FGSM
from project.src.robustness.attacks.pgd import PGD

# name used on the command line -> class
ATTACKS = {
    "fgsm": FGSM,          # 8.1, fixed L_inf budget
    "pgd": PGD,            # 8.1, fixed L_inf budget
    "deepfool": DeepFool,  # 8.2, minimal L2 perturbation
    "cw": CarliniWagnerL2,  # 8.2, minimal L2 perturbation
    "cos_pgd": CosinePGD,  # 8.4, track B: angular drift of the representation (no head, no labels)
    "svd_top": SVDTopPGD,  # 8.4, track B: suppress the k leading SVD directions
    "svd_tail": SVDTailPGD,  # 8.4, track B: excite the m weakest SVD directions
}
#: attacks that need the SVD basis of the model (svd_basis.load_or_compute_basis)
SVD_ATTACKS = ("svd_top", "svd_tail")

__all__ = ["Attack", "MinNormAttack", "Restarts", "FGSM", "PGD", "DeepFool", "CarliniWagnerL2",
           "FeaturePGD", "CosinePGD", "SVDTopPGD", "SVDTailPGD", "ATTACKS", "SVD_ATTACKS"]
