"""Random-number sources for bitstream generation (Mode B simulator).

A 'source' is a tensor U of uniforms in [0,1) with shape (L, *shape).  A bit stream
for probability p is X(t) = [U(t) < p].  Two streams sharing the same U are maximally
positively dependent; one using 1-U is maximally negatively dependent; independent
U's give independence.  This mirrors LFSR/comparator hardware: one RNG per 'source'.
"""
import torch


class Source:
    def __init__(self, L, shape=(), generator=None, device="cpu"):
        self.U = torch.rand((L, *shape), generator=generator, device=device)

    def bits(self, p, invert=False):
        """p broadcastable against (1, *shape).  Returns int8 tensor (L, *broadcast)."""
        U = 1 - self.U if invert else self.U
        return (U < p.unsqueeze(0)).to(torch.int8)


def lfsr_source(L, shape, taps=(32, 22, 2, 1), seed=1, device="cpu"):
    """Deterministic 32-bit Fibonacci LFSR sequence, one independent seed per element of shape.
    Useful for hardware-faithful checks; slower than Source (python loop over L)."""
    n = int(torch.tensor(shape).prod()) if len(shape) else 1
    state = (torch.arange(n, dtype=torch.int64) * 2654435761 + seed) & 0xFFFFFFFF
    state[state == 0] = 1
    out = torch.empty(L, n)
    for t in range(L):
        out[t] = state.float() / 2 ** 32
        fb = torch.zeros_like(state)
        for tp in taps:
            fb ^= (state >> (tp - 1)) & 1
        state = ((state << 1) | fb) & 0xFFFFFFFF
    return out.reshape(L, *shape)
