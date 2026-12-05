"""
Carlini & Wagner L2 attack (Carlini, Wagner, IEEE S&P 2017), untargeted variant.

Problem (Sec. V):   minimise  ||delta||_2^2 + c * f(x + delta)   s.t.  x + delta in [0, 1]^n

Objective f6 (the best of the 7 analysed in the paper), written on LOGITS Z (not on softmax):
    targeted   (paper):    f(x') = max( max_{i != t} Z(x')_i - Z(x')_t , -kappa )
    untargeted (here):     f(x') = max( Z(x')_y - max_{i != y} Z(x')_i , -kappa )
f <= 0  <=>  x' is no longer classified as y (with margin kappa).

Box constraint by change of variables (Sec. V-B, method 3):
    x' = 0.5 * (tanh(w) + 1)   ->  always in [0, 1],  w is optimised without constraints (Adam).

Constant c: "the smallest c for which f(x*) <= 0" found by (modified) binary search, separately for
every image; the best (smallest-norm) successful x' over all c values is returned.

Hyper-parameters:
    paper (Sec. V-C):  20 binary-search steps x 10 000 Adam iterations; footnote 9: "Adam converges to
                       95% of optimum within 1 000 iterations 92% of the time"
    authors' code:     binary_search_steps = 9, max_iterations = 10 000, learning_rate = 1e-2,
                       initial_const = 1e-3, abort_early = True, kappa (confidence) = 0
    Maciag & Sarwas (VISAPP 2026): binary search over c, T = 100 steps, kappa in {0, 0.5, 1}
    defaults here:     9 x 1 000, lr = 1e-3 (!), c0 = 1e-3, kappa = 0, abort_early = True

Why lr = 1e-3 instead of the authors' 1e-2: on an affine model, where the true minimal distance d*
is known, an independent NumPy implementation gave ||delta|| / d* = 1.08 - 1.17 (median) with
lr = 1e-2 - Adam keeps "chattering" around the kink of the hinge with an amplitude ~ lr, and the
relative error grows when d* is small (exactly the case of the most fragile models). With lr = 1e-3
the median was 1.000 - 1.004 already after 300 steps. Check on real models before the main run:
    --cw-lr 1e-2 vs 1e-3 and --cw-max-iter 100 / 1000 on one batch (see run_robustness.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from project.src.robustness.attacks.base import MinNormAttack


class CarliniWagnerL2(MinNormAttack):
    name = "cw"
    display_name = "C&W L2"

    def __init__(self, model, c_init: float = 1e-3, binary_steps: int = 9, max_iter: int = 1000,
                 lr: float = 1e-3, kappa: float = 0.0, abort_early: bool = True):
        super().__init__(model)
        self.c_init = float(c_init)
        self.binary_steps = int(binary_steps)
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.kappa = float(kappa)
        self.abort_early = bool(abort_early)

    def params(self):
        return {"c_init": self.c_init, "binary_steps": self.binary_steps, "max_iter": self.max_iter,
                "lr": self.lr, "kappa": self.kappa, "abort_early": self.abort_early}

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        C&W L2, wariant niecelowany (implementacja: Claude, z komentarzami krok po kroku).

        x : obrazy (B, 3, 32, 32) w [0, 1];  y : etykieta, OD KTÓREJ uciekamy (predykcja modelu na x)
        Zwróć x_adv: dla każdego obrazu NAJMNIEJSZE (w L2) znalezione zaburzenie, które zmieniło klasę;
        jeśli żadne c nie dało sukcesu -> oryginalny obraz.

        Wskazówki:
          1. Zmienna w przestrzeni tanh:  w0 = atanh(2 * x.clamp(1e-6, 1 - 1e-6) - 1)
          2. Stan wyszukiwania binarnego (tensory (B,)):  c = c_init,  lower = 0,  upper = 1e10
             best_l2 = +inf,  best_adv = x.clone()
          3. Pętla zewnętrzna: self.binary_steps razy
               w = w0.clone().requires_grad_(True);  opt = torch.optim.Adam([w], lr=self.lr)
               success_this_c = zeros(B, bool)
               Pętla wewnętrzna: self.max_iter razy
                  x_adv = 0.5 * (torch.tanh(w) + 1)
                  Z = self.model(x_adv)                                       # logity (B, C)
                  Z_y    = Z.gather(1, y[:, None]).squeeze(1)
                  Z_rest = Z z wartością -inf (lub bardzo małą) na pozycji y -> max po klasach
                  f  = clamp(Z_y - Z_rest_max, min=-self.kappa)               # f6, wersja niecelowana
                  l2 = ((x_adv - x) ** 2).flatten(1).sum(1)                   # KWADRAT normy
                  loss = (l2 + c * f).sum();  opt.zero_grad(); loss.backward(); opt.step()
                  sukces = (Z_y - Z_rest_max) < -self.kappa   (dla kappa = 0: argmax != y)
                  dla obrazów z sukcesem i sqrt(l2) < best_l2 -> zapisz best_l2, best_adv (x_adv.detach())
                  success_this_c |= sukces
                  abort_early: co max_iter // 10 kroków -> jeśli loss > 0.9999 * loss_sprzed_10% -> break
               Aktualizacja c (osobno dla każdego obrazu):
                  sukces:  upper = min(upper, c);  c = (lower + upper) / 2
                  porażka: lower = max(lower, c);  c = (lower + upper) / 2  jeśli upper < 1e10, inaczej c * 10
          4. return best_adv  (opcjonalnie self.last_info = {"best_c": ...})

        Uwaga praktyczna: model ma zamrożone wagi, więc Adam optymalizuje tylko w.
        Testy: python -m pytest project/tests/test_minnorm.py -k cw -q
        """
        B = x.shape[0]
        device = x.device
        x = x.detach()

        # ---------------------------------------------------------------- 1. zamiana zmiennych
        # Nie optymalizujemy obrazu x' wprost, tylko zmienną w, z której obraz powstaje przez
        #     x' = 0.5 * (tanh(w) + 1).
        # tanh daje wartości z (-1, 1), więc x' jest ZAWSZE w (0, 1) - nie trzeba niczego przycinać,
        # a Adam może przesuwać w bez ograniczeń (rozdz. V-B pracy, metoda 3).
        # Punkt startowy w0 odpowiada oryginalnemu obrazowi:  w0 = atanh(2x - 1).
        # Piksele równe dokładnie 0 lub 1 dałyby atanh(-1) = -inf / atanh(1) = +inf, dlatego
        # minimalnie odsuwamy je od brzegów (1e-6 to ~0.0003 poziomu jasności - nieistotne).
        w0 = torch.atanh(2 * x.clamp(1e-6, 1 - 1e-6) - 1)

        # ---------------------------------------------------------------- 2. stan wyszukiwania c
        # Stała c waży dwa cele:  ||delta||^2 (mało zmieniać)  vs  c * f (zmienić klasę).
        # Za małe c -> atak nie zmienia klasy; za duże c -> zmienia, ale "brutalnie" (duże delta).
        # Autorzy: najlepsze jest NAJMNIEJSZE c, przy którym atak się udaje. Szukamy go binarnie,
        # OSOBNO dla każdego obrazu (każdy obraz ma inną odległość od granicy), stąd tensory (B,).
        c = torch.full((B,), self.c_init, device=device)
        lower = torch.zeros(B, device=device)              # największe c, przy którym atak NIE wyszedł
        upper = torch.full((B,), 1e10, device=device)      # najmniejsze c, przy którym atak wyszedł

        # najlepszy (najbliższy) znaleziony przykład - pamiętany przez CAŁY atak, po wszystkich c
        best_l2 = torch.full((B,), float("inf"), device=device)
        best_adv = x.clone()                               # bez sukcesu -> zwracamy oryginał

        check_every = max(self.max_iter // 10, 1)          # co ile kroków sprawdzać abort_early

        # ---------------------------------------------------------------- 3. pętla zewnętrzna po c
        for _ in range(self.binary_steps):
            # Każda wartość c to osobne zadanie optymalizacji - startujemy od oryginału i od
            # "czystego" Adama (jego momenty z poprzedniego c byłyby mylące).
            w = w0.clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=self.lr)
            success_this_c = torch.zeros(B, dtype=torch.bool, device=device)
            prev_loss = float("inf")

            # ------------------------------------------------------------ pętla wewnętrzna (Adam)
            for it in range(self.max_iter):
                x_adv = 0.5 * (torch.tanh(w) + 1)          # aktualny kandydat, zawsze w [0, 1]
                Z = self.model(x_adv)                      # LOGITY (B, C) - nie softmax!

                # f6 w wersji niecelowanej:  f = max( Z_y - max_{i != y} Z_i , -kappa )
                #   Z_y              - logit klasy, od której uciekamy
                #   max_{i != y} Z_i - najsilniejsza z POZOSTAŁYCH klas (maskujemy y wartością -inf)
                # margin > 0  -> model wciąż wybiera y;   margin < 0 -> wybiera inną klasę.
                # clamp(min=-kappa): gdy margines osiągnie -kappa, ten człon przestaje "ciągnąć"
                # (gradient 0) i zostaje tylko ||delta||^2, które cofa obraz w stronę oryginału -
                # dzięki temu optimum leży tuż za granicą, a nie daleko za nią.
                Z_y = Z.gather(1, y[:, None]).squeeze(1)
                y_mask = F.one_hot(y, num_classes=Z.shape[1]).bool()
                Z_other = Z.masked_fill(y_mask, float("-inf")).amax(dim=1)
                margin = Z_y - Z_other
                f = torch.clamp(margin, min=-self.kappa)

                # KWADRAT normy L2 (jak w pracy) - gładki, prosty gradient 2*delta
                l2_sq = ((x_adv - x) ** 2).flatten(1).sum(dim=1)

                # suma po batchu: każdy obraz ma własne c, a jego składnik straty zależy tylko od
                # jego własnego w, więc jeden backward liczy gradienty wszystkich obrazów naraz
                loss = (l2_sq + c * f).sum()
                opt.zero_grad()
                loss.backward()                            # gradient tylko do w - wagi modelu zamrożone
                opt.step()

                # zapamiętaj najlepszy dotychczasowy przykład Używamy x_adv i margin sprzed kroku
                # Adama - to spójna para (dla tego właśnie x_adv policzyliśmy logity).
                with torch.no_grad():
                    success = margin < -self.kappa         # kappa = 0: inna klasa niż y
                    l2 = l2_sq.sqrt()
                    improved = success & (l2 < best_l2)
                    best_l2 = torch.where(improved, l2, best_l2)
                    best_adv[improved] = x_adv[improved].detach()
                    success_this_c |= success

                # abort_early (kod autorów): co 10% kroków sprawdzamy, czy strata jeszcze spada
                # (o więcej niż 0.01%). Jeśli nie - dalsze kroki niewiele dadzą, oszczędzamy czas.
                if self.abort_early and (it + 1) % check_every == 0:
                    if loss.item() > prev_loss * 0.9999:
                        break
                    prev_loss = loss.item()

            # ------------------------------------------------------------ aktualizacja c (per obraz)
            # sukces  -> c wystarczyło; może mniejsze też wystarczy:  upper = c, idź w dół (połowa)
            # porażka -> c za małe:  lower = c; jeśli znamy już górną granicę -> połowa przedziału,
            #            jeśli nie (upper = 1e10) -> zwiększ c 10x (szybko znajdź rząd wielkości)
            with torch.no_grad():
                upper = torch.where(success_this_c, torch.minimum(upper, c), upper)
                lower = torch.where(success_this_c, lower, torch.maximum(lower, c))
                c = torch.where(upper < 1e10, (lower + upper) / 2, c * 10)

        # najmniejsze c, przy którym atak się udał (nan = nie udał się dla żadnego c) - do analizy
        self.last_info = {"best_c": torch.where(upper < 1e10, upper, torch.full_like(upper, float("nan")))}
        return best_adv
