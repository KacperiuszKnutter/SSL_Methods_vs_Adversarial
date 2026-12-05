from __future__ import annotations

import inspect
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from project.src.robustness.attacks.pgd import PGD


def _pgd_uses_hooks() -> bool:
    """Czy pętla PGD.perturb woła self.prepare(...) i self.loss(...) (a nie wpisane na sztywno CE)?"""
    try:
        src = inspect.getsource(PGD.perturb)
    except (OSError, TypeError):  # brak źródła (np. skompilowany moduł) - nie blokujemy
        return True
    return "self.prepare(" in src and "self.loss(" in src


class FeaturePGD(PGD):
    """
    Wspólna część toru B.

    ZMIANA względem PGD: prepare() liczy raz cechy czystych obrazów paczki, z_clean = f(x).
    DLACZEGO: Cosine-PGD porównuje f(x_adv) z f(x) w każdym z 20 kroków. f(x) się nie zmienia, więc liczymy
    je raz (bez gradientu), a nie 20 razy. Nie w __init__, bo jeden obiekt ataku (dla danego eps) jest używany
    na wielu paczkach - czyste obrazy, a więc i z_clean, są inne w każdym wywołaniu perturb().
    """
    feature_attack = True  # run_robustness / evaluator: liczyć bazę SVD i metryki przestrzeni cech

    def __init__(self, model, eps: float, alpha: Optional[float] = None, steps: int = 20,
                 random_start: bool = True):
        # Zabezpieczenie: gdyby pętla PGD nadal liczyła CE na sztywno, "atak na cechy" po cichu byłby
        # zwykłym PGD z etykietami - wyniki 8.4 byłyby bezwartościowe, a nikt by tego nie zauważył.
        if not _pgd_uses_hooks():
            raise RuntimeError("PGD.perturb() must call self.prepare(x, y) before the loop and "
                               "self.loss(x_adv, y) inside it (see attacks/pgd.py)")
        # BEZ ZMIAN względem PGD: eps, alpha = eps/4, 20 kroków, losowy start - te same hiperparametry co w 8.1,
        # dzięki czemu tor A i tor B różnią się tylko celem ataku.
        super().__init__(model, eps, alpha=alpha, steps=steps, random_start=random_start)
        self.z_clean: Optional[torch.Tensor] = None

    def prepare(self, x: torch.Tensor, y: torch.Tensor) -> None:
        with torch.no_grad():                               # stała - bez grafu obliczeń
            self.z_clean = self.model.features(x).detach()  # (B, d)

    def features(self, x_adv: torch.Tensor) -> torch.Tensor:
        """
        f(x_adv) Z grafem obliczeń: normalizacja -> enkoder -> pooling (RobustClassifier.features).
        ZMIANA względem PGD: w PGD strata szła przez self.model(x_adv) = głowica(enkoder(x_adv)); tutaj
        zatrzymujemy się przed głowicą. Gradient i tak płynie przez cały enkoder aż do pikseli.
        """
        return self.model.features(x_adv)


class CosinePGD(FeaturePGD):
    """
    Tor B: maksymalny OBRÓT wektora cech względem cech czystego obrazu (plan, pkt 7A).
    Pytanie: jak łatwo, w budżecie eps, zniszczyć "tożsamość" obrazu w przestrzeni reprezentacji?
    Kosinus nie zależy od długości wektora, więc wynik jest porównywalny między modelami 512-D i 2048-D
    (rygor 2 planu), czego nie dałaby surowa norma ||f(x_adv) - f(x)||.
    """
    name = "cos_pgd"
    display_name = "Cosine-PGD"

    def loss(self, x_adv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # ZMIANA względem PGD: zamiast CE(logity, y) -> 1 - cos(f(x_adv), f(x)); y jest ignorowane.
        z = self.features(x_adv)                                           # (B, d), z grafem
        drift = 1.0 - F.cosine_similarity(z, self.z_clean, dim=1)          # (B,), 0 = brak obrotu, 2 = przeciwny
        # Średnia po paczce, tak jak F.cross_entropy w PGD (reduction="mean"). Obrazy w paczce nie wpływają na
        # siebie (BatchNorm w trybie eval), więc gradient obrazu i to jego własny gradient / B - a ponieważ PGD
        # bierze tylko ZNAK gradientu, skala 1/B nie ma znaczenia.
        # PGD idzie w górę straty -> zwracamy dryf z plusem (chcemy go ZWIĘKSZYĆ).
        # Uwaga: dla x_adv = x kosinus = 1 jest maksimum i gradient = 0 - pierwszy krok umożliwia dopiero
        # losowy start PGD (rygor 1 planu); bez niego atak stałby w miejscu.
        return drift.mean()


class _SVDPGD(FeaturePGD):
    """
    Wspólna część ataków widmowych.
    ZMIANA względem PGD: atak dostaje w konstruktorze bazę SVD modelu (mu, V) - stałe, policzone wcześniej
    na czystych cechach zbioru TRENINGOWEGO (rygor 3 planu: brak przecieku danych testowych).
    """

    def __init__(self, model, eps: float, basis: Dict[str, torch.Tensor], alpha: Optional[float] = None,
                 steps: int = 20, random_start: bool = True):
        super().__init__(model, eps, alpha=alpha, steps=steps, random_start=random_start)
        if basis is None:
            raise ValueError(f"{type(self).__name__} needs the SVD basis (svd_basis.load_or_compute_basis)")
        self.mu = basis["mu"]          # (d,)   średnia cech treningowych
        self.V_all = basis["V"]        # (d, d) kolumny = kierunki SVD, od największej wariancji do najmniejszej
        self.d = int(self.V_all.shape[0])

    def coords(self, z: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Współrzędne cech wzdłuż wybranych kierunków: (z - mu) @ V  -> (B, liczba kierunków).
        Centrowanie (- mu) jest konieczne: cechy po ReLU są nieujemne i mają dużą średnią; bez centrowania
        "energia" mierzyłaby głównie średnią, a nie wariancję, którą opisują kierunki SVD (tak jak w rozdziale 6).
        """
        return (z - self.mu) @ V


class SVDTopPGD(_SVDPGD):
    """
    Tor B: WYGASZENIE energii w k wiodących kierunkach SVD (plan, pkt 8, wariant 1).
    Pytanie: czy małe zaburzenie pikseli potrafi wyprowadzić reprezentację z jej głównych osi?
    Hipoteza z planu: modele o niskim r_eff (informacja skupiona w kilku osiach) załamią się najszybciej.
    """
    name = "svd_top"
    display_name = "SVD top-k"

    def __init__(self, model, eps: float, basis: Dict[str, torch.Tensor], k: int = 10, **kw):
        super().__init__(model, eps, basis, **kw)
        self.k = int(k)
        self.V = self.V_all[:, :self.k]                # (d, k) - k wiodących kierunków

    def params(self):
        return {**super().params(), "k": self.k}

    def loss(self, x_adv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # ZMIANA względem PGD: zamiast CE(logity, y) -> energia cech w k wiodących kierunkach; y ignorowane.
        a = self.coords(self.features(x_adv), self.V)  # (B, k)
        energy = (a ** 2).sum(1)                       # (B,) = ||V_k^T (f(x_adv) - mu)||^2
        # Chcemy energię ZMNIEJSZYĆ, a pętla PGD zawsze idzie w GÓRĘ straty -> znak minus.
        return -energy.mean()


class SVDTailPGD(_SVDPGD):
    """
    Tor B: WZBUDZENIE energii w m najsłabszych kierunkach SVD (plan, pkt 8, wariant 2).
    Na czystych danych te kierunki prawie się nie zmieniają (głowica praktycznie z nich nie korzysta).
    Pytanie: czy da się je sztucznie "rozpompować" i czy taki fałszywy sygnał przenika do decyzji modelu?
    Domyślnie m = d/2 - dolna połowa widma (256 kierunków dla ResNet-18, 1024 dla ResNet-50).
    """
    name = "svd_tail"
    display_name = "SVD tail-m"

    def __init__(self, model, eps: float, basis: Dict[str, torch.Tensor], m: Optional[int] = None, **kw):
        super().__init__(model, eps, basis, **kw)
        self.m = int(m) if m else self.d // 2
        self.V = self.V_all[:, -self.m:]               # (d, m) - m najsłabszych kierunków

    def params(self):
        return {**super().params(), "m": self.m}

    def loss(self, x_adv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # ZMIANA względem PGD: zamiast CE(logity, y) -> energia cech w m najsłabszych kierunkach; y ignorowane.
        a = self.coords(self.features(x_adv), self.V)  # (B, m)
        energy = (a ** 2).sum(1)                       # (B,) = ||V_m^T (f(x_adv) - mu)||^2
        # Chcemy energię ZWIĘKSZYĆ - zgodnie z kierunkiem PGD, więc znak plus.
        return energy.mean()
