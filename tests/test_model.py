import torch

from infilling.model import InfillGRU, prepare_input


def fenetre_inventee(B=4, L=192):
    torch.manual_seed(0)
    x = (torch.rand(B, 2, 88, L) < 0.05).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    metrique = torch.zeros(B, 2, L, dtype=torch.uint8)
    metrique[:, 0, 0:144:48] = 1                         # débuts de mesure
    metrique[:, 1, 0:144:12] = 1                         # débuts de temps
    return x, masque, metrique, valide


def test_formes_et_fuite():
    x, masque, metrique, valide = fenetre_inventee()
    entree = prepare_input(x, masque, metrique, valide)
    assert entree.shape == (4, 192, 180)
    assert entree[:, 48:96, :176].abs().sum() == 0       # cases cachées invisibles

    model = InfillGRU(largeur=32, n_couches=2).eval()   # petit réseau : test rapide
    with torch.no_grad():
        ref = model(x, masque, metrique, valide)
        assert ref.shape == (4, 2, 88, 192)

        x_cache = x.clone()
        x_cache[:, :, :, 48:96] = 1 - x_cache[:, :, :, 48:96]     # on change les cases cachées
        assert torch.equal(model(x_cache, masque, metrique, valide), ref)

        x_visible = x.clone()
        x_visible[:, :, :, 0:48] = 1 - x_visible[:, :, :, 0:48]   # on change des cases visibles
        assert not torch.equal(model(x_visible, masque, metrique, valide), ref)


if __name__ == "__main__":
    test_formes_et_fuite()
    print("test_model : OK")