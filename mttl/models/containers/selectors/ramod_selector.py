from dataclasses import dataclass

from mttl.models.containers.selectors.base import Selector, artifacts_cache
from mttl.models.containers.selectors.per_token_selector import (
    PerTokenSelector,
    PerTokenSelectorConfig,
)


def compute_ramod_embeddings(
    library,
    selector_data_id=None,
    ab_only=True,
    tie_params=None,
    tie_op="concat",
    recompute_prototypes=False,
) -> str:
    from mttl.models.library.library_transforms import (
        RaModTransform,
        RaModTransformConfig,
    )

    cfg = RaModTransformConfig(
        name=selector_data_id,
        ab_only=ab_only,
        tie_params=tie_params or "default",
        tie_op=tie_op,
    )
    RaModTransform(cfg).transform(
        library,
        recompute=recompute_prototypes,
        persist=True,
    )
    return cfg.save_name


@dataclass
class RaModSelectorConfig(PerTokenSelectorConfig):
    router_temp: float = 1.0
    top_k: int = -1
    proto_init: str = "ramod"
    input_norm_fn: str = "id"
    proto_norm_fn: str = "id"


@Selector.register("ramod_router", RaModSelectorConfig)
class RamodSelector(PerTokenSelector):
    @classmethod
    @artifacts_cache
    def load_from_library(cls, config):
        """Fetches prototypes from the library."""
        from mttl.models.library.library_transforms import RaModTransform

        return RaModTransform.fetch(config.library_id, config.selector_data_id)
