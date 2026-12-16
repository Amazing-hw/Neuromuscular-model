"""Regression checks for comparable masking ablations."""
import pytest
import torch

from semg_fm.pose_transfer.model import make_mask


@pytest.mark.parametrize('tokens, ratio', [(3, .5), (10, .7), (50, .5), (51, .33)])
def test_structured_policies_have_the_same_nonempty_budget(tokens, ratio):
    counts = []
    for policy in ('temporal', 'channel', 'mixed'):
        mask = make_mask(32, tokens, 'cpu', ratio, policy=policy)
        assert mask.dtype == torch.bool
        assert not mask[:, 0].any()
        count = mask.sum(dim=(1, 2))
        assert torch.all(count == count[0])
        assert 0 < count[0] < (tokens - 1) * 16
        counts.append(count)
    assert torch.equal(counts[0], counts[1]) and torch.equal(counts[1], counts[2])


def test_geometry_distinguishes_temporal_forecasting_from_channel_completion():
    for policy, full_times in [('temporal', 25), ('channel', 0), ('mixed', 12)]:
        mask = make_mask(64, 50, 'cpu', .5, 3, torch.Generator().manual_seed(27), policy=policy)
        fully_hidden = mask.all(-1)
        assert torch.all(fully_hidden.sum(-1) == full_times)
        assert torch.all(mask.sum((1, 2)) == 25 * 16)
        partial = mask[mask.any(-1) & ~fully_hidden]
        if policy == 'temporal':
            assert len(partial) == 0
        else:
            # One contiguous (possibly wrapped) electrode arc has two edges.
            assert torch.all((partial != partial.roll(1, -1)).sum(-1) == 2)
        if policy != 'channel':
            assert ((fully_hidden[:, 1:] & fully_hidden[:, :-1]).sum(1) > 0).all()


def test_masks_follow_generator_independently_of_global_rng():
    def draw(seed):
        return make_mask(7, 50, 'cpu', generator=torch.Generator().manual_seed(seed), policy='mixed')

    a = draw(20)
    torch.rand(100)
    assert torch.equal(a, draw(20))
    assert not torch.equal(a, draw(21))
