"""
DeepFool - minimal L2 perturbation (Moosavi-Dezfooli, Fawzi, Frossard, CVPR 2016), multi-class
version (Algorithm 2 of the paper).

Robustness of the classifier at x (eq. 1):      Delta(x) = min ||r||_2  s.t.  k(x + r) != k(x)
Average robustness (eq. 15):                    rho_adv  = 1/|D| * sum_x ||r(x)||_2 / ||x||_2

Idea: around the current point x_i the network is replaced by its linearisation. For an AFFINE
classifier the closest point on the boundary between class k(x0) and class k has a closed form,
so every iteration jumps exactly onto the boundary of the linearised model:

    w'_k = grad f_k(x_i) - grad f_k0(x_i)          f'_k = f_k(x_i) - f_k0(x_i)        (k != k0)
    l    = argmin_k |f'_k| / ||w'_k||_2                                   (closest hyperplane)
    r_i  = |f'_l| / ||w'_l||_2^2 * w'_l                                   (orthogonal projection)

The loop ends when the label changes. The total perturbation is multiplied by (1 + overshoot)
so that the point lands on the OTHER side of the boundary (paper: overshoot = 0.02).
For an affine classifier DeepFool is exact after one iteration; for a network it typically needs
fewer than 3 iterations (paper, Sec. 4.2) and gives an UPPER bound of the true minimal distance.

Hyper-parameters (paper / reference implementation github.com/lts4/deepfool):
    overshoot = 0.02, max_iter = 50, num_classes = 10 (all CIFAR-10 classes are candidates).
Deviation from the paper: x_i is clipped to [0, 1] after every step (valid image).
"""
from __future__ import annotations

import torch

from project.src.robustness.attacks.base import MinNormAttack


class DeepFool(MinNormAttack):
    name = "deepfool"
    display_name = "DeepFool"

    def __init__(self, model, overshoot: float = 0.02, max_iter: int = 50, num_classes: int = 10):
        super().__init__(model)
        self.overshoot = float(overshoot)
        self.max_iter = int(max_iter)
        self.num_classes = int(num_classes)

    def params(self):
        return {"overshoot": self.overshoot, "max_iter": self.max_iter, "num_classes": self.num_classes}

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        DeepFool L2, wersja wieloklasowa (Algorytm 2).

        x : obrazy (B, 3, 32, 32) w [0, 1];  y : etykieta, OD KTÓREJ uciekamy (predykcja modelu na x)
        Zwróć x_adv tego samego kształtu, w [0, 1].

        Wskazówki (liczone wsadowo, ale każdy obraz ma własną pętlę "aktywności"):
          1. r_tot = zeros_like(x);  x_i = x.clone();  active = ones(B, bool);  n_iter = zeros(B)
          2. Powtarzaj max(self.max_iter) razy, dopóki active.any():
               a) x_i.requires_grad_(True);  f = self.model(x_i)            # logity (B, C)
               b) jeśli argmax f != y -> obraz przestaje być aktywny (już zmienił klasę)
               c) gradient JEDNEGO logitu k dla całego batcha naraz:
                      g_k = torch.autograd.grad(f[:, k].sum(), x_i, retain_graph=True)[0]
                  (obrazy w batchu są niezależne, bo BatchNorm jest w trybie eval), osobno g_y
                  (gradient logitu klasy y każdego obrazu: f.gather(1, y[:, None]).sum()).
               d) dla każdego k != y:  w_k = g_k - g_y,   f'_k = f_k - f_y
                  odległość do hiperpłaszczyzny:  |f'_k| / (||w_k||_2 + 1e-8)
                  dla k == y ustaw odległość na +inf (to nie jest klasa docelowa)
               e) l = argmin po k;  r_i = (|f'_l| + 1e-4) / ||w_l||_2^2 * w_l
                  (+1e-4 jak w kodzie autorów - żeby nie utknąć dokładnie NA granicy)
               f) r_tot += r_i tylko dla aktywnych obrazów;  n_iter += active
               g) x_i = clamp(x + (1 + self.overshoot) * r_tot, 0, 1).detach()
          3. x_adv = clamp(x + (1 + self.overshoot) * r_tot, 0, 1)
          4. (opcjonalnie) self.last_info = {"n_iter": n_iter}  - średnia liczba iteracji trafi do tabeli


        Testy: python -m pytest project/tests/test_minnorm.py -k deepfool -q
        (model liniowy -> znana analityczna odległość od granicy; DeepFool musi ją trafić z dokładnością
         do overshootu w 1 iteracji)
        """

        # tak the batch from tensor ( Batch , channels , Width, Height )
        B = x.shape[0]
        # place where tensor is stored vram or ram
        device = x.device

        # initialize parameters for entire batch
        #  było np.zeros_like(x) - to tablica NumPy, nie tensor. Na GPU rzuca błąd
        # (NumPy nie umie czytać z VRAM), a na CPU "r_tot += tensor" miesza NumPy z PyTorchem.
        # Cała pętla musi pracować na tensorach PyTorcha na tym samym urządzeniu co x.
        r_tot = torch.zeros_like(x)
        x_i = x.clone()
        active = torch.ones(B, dtype=torch.bool, device=device)
        n_iter = torch.zeros(B, dtype=torch.int32, device=device)

        for _ in range(self.max_iter):
            # if all the input imgs changed their class already
            if not active.any():
                break

            # tell autograd to calculate all forward pass operations on x_i
            x_i.requires_grad_(True)
            logits = self.model(x_i)
            # POPRAWKA  kopia logitów BEZ grafu obliczeń - do liczenia odległości i kroku r_i.
            # Wcześniej f_diff (z grafem) trafiało do best_f_diff -> r_i -> r_tot -> x_i, więc graf
            # rósł z każdą iteracją (pamięć), a zwracany obraz był "podpięty" pod autograd.
            # Grafu potrzebujemy tylko do torch.autograd.grad; same wartości f_k bierzemy z kopii.
            logits_val = logits.detach()

            # which images need to be attacked still
            pred = logits_val.argmax(dim=1)
            active = active & (pred == y)
            if not active.any():
                break

            # calculate grad for starter final class (y)
            # POPRAWKA  squeeze(1) zamiast squeeze() - przy batchu 1 obrazu squeeze() usuwa
            # WSZYSTKIE wymiary i zostaje skalar (zdarza się w galerii, która atakuje 1 obraz).
            f_y = logits.gather(1, y.unsqueeze(1)).squeeze(1)          # (B,), z grafem
            f_y_val = logits_val.gather(1, y.unsqueeze(1)).squeeze(1)  # (B,), bez grafu
            # grad between x_i for entire batch at once
            # POPRAWKA autograd.grad liczy gradient SKALARA. f_y ma kształt (B,) -> błąd
            # "grad can be implicitly created only for scalar outputs". Sumujemy po batchu:
            # obrazy są niezależne (BatchNorm w trybie eval), więc gradient sumy względem x_i[b]
            # to dokładnie gradient f_y[b] względem x_i[b] - tak samo jak zrobiłeś dla f_k.
            g_y = torch.autograd.grad(f_y.sum(), x_i, retain_graph=True)[0]

            # find closest hyperplane
            min_dist = torch.full((B,), float('inf'), device=device)
            best_w = torch.zeros_like(x_i)
            best_f_diff = torch.zeros(B, device=device)

            for k in range(self.num_classes):
                f_k = logits[:, k]
                g_k = torch.autograd.grad(f_k.sum(), x_i, retain_graph=True)[0]

                w_k = g_k - g_y                         # normalna hiperpłaszczyzny y|k (zlinearyzowanej)
                f_diff = logits_val[:, k] - f_y_val     # f'_k = f_k - f_y   (POPRAWKA 4: bez grafu)
                # L2 norm of vector w_k ( flatten the dimensions C x H x W )
                w_k_norm = w_k.view(B, -1).norm(p=2, dim=1)

                # distance from hyperplane of class to  k
                dist_k = f_diff.abs() / (w_k_norm + 1e-8)
                # ignore dist to itself
                dist_k[k == y] = float('inf')

                # best closest hyperplane for each image
                mask = dist_k < min_dist
                min_dist[mask] = dist_k[mask]
                best_w[mask] = w_k[mask]
                best_f_diff[mask] = f_diff[mask]

            x_i = x_i.detach()  # discard the history of calcs tensor

            # move ort r_i
            best_w_norm2 = best_w.view(B, -1).norm(p=2, dim=1) ** 2
            scalar = (best_f_diff.abs() + 1e-4) / (best_w_norm2 + 1e-8)

            # fit the scalar dims (B,) to vect (B, C, H, W)
            r_i = scalar.view(B, 1, 1, 1) * best_w

            # acummulate perturb for active images only
            active_mask = active.view(B, 1, 1, 1)
            r_tot += torch.where(active_mask, r_i, torch.zeros_like(r_i))
            n_iter += active.int()

            # apply changes for x_i
            x_i = torch.clamp(x + (1 + self.overshoot) * r_tot, 0.0, 1.0)

        # save stats
        # POPRAWKA  ewaluator zapisuje liczbę iteracji DLA KAŻDEGO OBRAZU (tensor (B,)),
        # a średnią liczy sam. Średnia (.mean().item()) jako jedna liczba psuła łączenie batchy.
        self.last_info = {"n_iter": n_iter}

        # return final img after the attack
        return torch.clamp(x + (1 + self.overshoot) * r_tot, 0.0, 1.0)
