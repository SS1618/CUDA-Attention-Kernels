import torch
from sdpa_lib.base import BaseSDPA
from sdpa_lib.registry import register_variants
from torch.nn.attention import SDPBackend, sdpa_kernel

@register_variants("flash_pytorch_sdpa")
class FlashPytorchSDPA(BaseSDPA):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(Q, K, V)

@register_variants("efficient_pytorch_sdpa")
class EfficientPytorchSDPA(BaseSDPA):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(Q, K, V)


@register_variants("CUDNN_pytorch_sdpa")
class CUDNNPytorchSDPA(BaseSDPA):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(Q, K, V)

@register_variants("math_pytorch_sdpa")
class MathPytorchSDPA(BaseSDPA):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        with sdpa_kernel(SDPBackend.MATH):
            return torch.nn.functional.scaled_dot_product_attention(Q, K, V)