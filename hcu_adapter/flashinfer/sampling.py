"""Lazy bridges to SGLang's HIP probability-renormalization kernels."""


def _check_probs(probs, check_nan):
    if check_nan and probs.isnan().any().item():
        raise ValueError("Input probabilities contain NaN.")


def top_p_renorm_probs(probs, top_p, check_nan=False):
    _check_probs(probs, check_nan)
    if probs.device.type == "cpu":
        from sgl_kernel.sampling import top_p_renorm_prob
    else:
        from sglang.kernels.ops.sampling.renorm_triton import (
            top_p_renorm_probs_triton as top_p_renorm_prob,
        )

    return top_p_renorm_prob(probs, top_p).to(dtype=probs.dtype)


def top_k_renorm_probs(probs, top_k, check_nan=False):
    _check_probs(probs, check_nan)
    if probs.device.type == "cpu":
        from sgl_kernel.sampling import top_k_renorm_prob
    else:
        from sglang.kernels.ops.sampling.renorm_triton import (
            top_k_renorm_probs_triton as top_k_renorm_prob,
        )

    return top_k_renorm_prob(probs, top_k).to(dtype=probs.dtype)
