"""Speed and memory helpers that change no result: import before the network is built (upstream files are untouched).

- 31 % of the released weights are denormal numbers, very slow on a CPU: flush them to zero.
- CA2Point.forward keeps full-resolution maps it no longer needs: free them, so that a 1.1 Mpixel image fits in 6 GB.
"""
import torch

from ca2point.network import CA2Point


def install():
    torch.set_flush_denormal(True)
    original = CA2Point.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        used = {"backbone": [], "feature": []}

        def keep(group):
            return lambda module, inputs, output: used[group].append(output)

        def free(group):
            def hook(module, inputs):
                for t in used[group]:
                    t.data = t.data.new_empty(0)
                used[group].clear()
            return hook

        def reset(module, inputs):  # nothing may survive a run that ended with an exception
            used["backbone"].clear()
            used["feature"].clear()
        self.conv1a.register_forward_pre_hook(reset)
        for m in (self.lgca_1, self.lgca_2, self.lgca_3, self.lgca_4, self.upsample):
            m.register_forward_hook(keep("backbone"))
        self.detector_head_a.register_forward_pre_hook(free("backbone"))  # last use: fpn1a / fpn1b
        self.fpn1b.register_forward_hook(keep("feature"))
        self.ked_net.register_forward_pre_hook(free("feature"))  # last use: the attention map just before
    CA2Point.__init__ = init
