import torch

from infilling.train import masked_loss


def lot_invente(B=4, L=192):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(B, 2, 88, L, generator=g) < 0.05).to(torch.uint8)
    masque = torch.zeros(B, L, dtype=torch.bool)
    masque[:, 48:96] = True
    valide = torch.zeros(B, L, dtype=torch.bool)
    valide[:, :144] = True
    logits = torch.randn(B, 2, 88, L, generator=g)
    return x, masque, valide, logits


def test_perte_ignore_le_visible():
    x, masque, valide, logits = lot_invente()
    ref, _ = masked_loss(logits, x, masque, valide)
    autre = logits.clone()
    autre[..., :48] = 100.0                      
    autre[..., 150:] = -100.0              
    perte, _ = masked_loss(autre, x, masque, valide)
    assert torch.equal(perte, ref)


def test_perte_reagit_au_cache():
    x, masque, valide, logits = lot_invente()
    ref, _ = masked_loss(logits, x, masque, valide)
    autre = logits.clone()
    autre[..., 60] = 100.0
    perte, _ = masked_loss(autre, x, masque, valide)
    assert not torch.equal(perte, ref)


def test_prediction_parfaite():
    x, masque, valide, _ = lot_invente()
    logits = (x.float() * 2 - 1) * 30         
    perte, par_calque = masked_loss(logits, x, masque, valide)
    assert par_calque.shape == (2,)
    assert perte.item() < 1e-6


if __name__ == "__main__":
    test_perte_ignore_le_visible()
    test_perte_reagit_au_cache()
    test_prediction_parfaite()
    print("test_train : OK")