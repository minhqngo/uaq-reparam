"""QuRL's components for VeRL v0.9.1, loaded into VeRL's workers by name.

  acr           loss_mode=qurl_acr: TIS weight min(rho, C) and ACR's upper clip bound (QuRL Eq. 9), on qurl.loss.
  r5_optim      QURL_OPT=r5|plain: Theorem 2(b)-(c) per-group optimizer settings and clipping rule (c) for the FSDP2
                actor (arm R5), or the same code path with plain settings (the arms R5 is compared with); on qurl.optim.
  int8_rollout  QuRLWorkerExtension: the INT8 W8A8 rollout re-quantized at every weight sync. vLLM imports it by name
                in its worker processes (engine_kwargs.vllm.worker_extension_cls), so it is not imported here.

The training workers import this package through actor_rollout_ref.model.external_lib=qurl.verl, which registers the
loss and patches the actor's optimizer; the workers find it on PYTHONPATH (qurl/src, set by experiments/common/env.sh).
The package must not be installed into VeRL's virtual environment: its `uv sync --frozen` removes unknown packages.
"""
from . import acr  # noqa: F401  (registers the policy loss)
from . import r5_optim  # noqa: F401  (patches VeRL's FSDP actor optimizer when QURL_OPT is set)
