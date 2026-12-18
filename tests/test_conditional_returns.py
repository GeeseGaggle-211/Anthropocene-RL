"""Check nesting, tie masking, equal weight by subject and the direction of scarcity."""

import math

import pytest
import torch

from anthropocene_rl.three_graph import conditional_probe as c


def test_only_trainer_sees_subjects_and_no_subject_equals_global():
    y = torch.randn((7, len(c.d.FIELDS)), generator=torch.Generator().manual_seed(24))
    y[:3, c.INDEX[0]] = 1.0
    y[:, c.INDEX[3]] = 5.0
    logits = torch.randn((7, 6), generator=torch.Generator().manual_seed(25), requires_grad=True)
    sizes = [3, 4]
    freq = torch.linspace(0.4, 1.0, 6)
    joint = c.p.choices(logits, y, sizes, freq, targets=c.targets)
    fac = c.Conditional([[], []])
    same = fac(logits, y, sizes, freq, targets=c.targets)
    torch.testing.assert_close(same, joint, rtol=0, atol=0)
    gradients = torch.autograd.grad(same, logits)[0]
    assert not gradients[:3, 0].any() and not gradients[:, 3].any()
    assert torch.equal(c.targets(y)[:, -1], -y[:, c.INDEX[-1]])
    with pytest.raises(ValueError, match="inspection"):
        c.fit(None, 83)


def test_extra_preference_between_two_losing_moves_and_equal_question_mass():
    # The global maximum is not in the local comparison. The local
    # preference gives the better of the two moves a gradient.
    q = torch.zeros(4, 2, requires_grad=True)
    labels = torch.tensor([[3.0, 3.0], [2.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
    before, valid = c.lesson(q, labels, [])
    local, mask = c.lesson(q, labels, [[torch.tensor([1, 2])]])
    torch.testing.assert_close(valid, mask)
    assert float(local[0].detach()) == pytest.approx((math.log(4) + math.log(2)) / 2)
    assert local[1].item() == before[1].item()
    grad = torch.autograd.grad(local.mean(), q)[0]
    assert grad[1, 0] < 0 < grad[2, 0] and grad[1, 1] == grad[2, 1]


def test_subjects_have_equal_weight_even_with_different_numbers_of_sets():
    q = torch.tensor([[2.0], [1.0], [0.5], [0.3]], requires_grad=True)
    y = torch.arange(4.0)[:, None]
    a, b = torch.tensor([0, 1]), torch.tensor([1, 2, 3])
    left, mask = c.lesson(q, y, [[a], [b, b]])
    right, _ = c.lesson(q, y, [[a], [b]])
    torch.testing.assert_close(left, right)
    assert mask.item() == 1
    loss, valid = c.lesson(q, y * 0, [[a], [b, b]])
    assert valid.item() == 0 and loss.item() == 0
