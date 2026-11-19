from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from modality_catalog import load_configured_static_text_embeddings


def _relu_without_fused_encoder_fastpath(x: torch.Tensor) -> torch.Tensor:
    """ReLU callable that keeps float-mask encoder layers on the SDPA path."""
    return F.relu(x)


def resolve_encoder_initialization(
    config: dict | None,
    *,
    n_layers: int,
) -> dict[str, bool | float | str]:
    """Validate and resolve opt-in Transformer encoder initialization settings."""
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("model.encoder_initialization must be a mapping")
    allowed = {
        "independent_layers",
        "residual_projection_scale",
        "zero_residual_projection_biases",
    }
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(
            f"unknown model.encoder_initialization settings: {unknown}"
        )

    independent_layers = config.get("independent_layers", False)
    zero_biases = config.get("zero_residual_projection_biases", False)
    if not isinstance(independent_layers, bool):
        raise ValueError(
            "model.encoder_initialization.independent_layers must be true or false"
        )
    if not isinstance(zero_biases, bool):
        raise ValueError(
            "model.encoder_initialization.zero_residual_projection_biases "
            "must be true or false"
        )

    configured_scale = config.get("residual_projection_scale", "none")
    if configured_scale == "none":
        scale = 1.0
        scale_name = "none"
    elif configured_scale == "inverse_sqrt_2x_layers":
        if n_layers <= 0:
            raise ValueError(
                "inverse-sqrt residual scaling requires n_layers to be positive"
            )
        scale = 1.0 / math.sqrt(2.0 * n_layers)
        scale_name = "inverse_sqrt_2x_layers"
    elif (
        isinstance(configured_scale, (int, float))
        and not isinstance(configured_scale, bool)
        and math.isfinite(float(configured_scale))
        and float(configured_scale) > 0.0
    ):
        scale = float(configured_scale)
        scale_name = "custom"
    else:
        raise ValueError(
            "model.encoder_initialization.residual_projection_scale must be "
            "'none', 'inverse_sqrt_2x_layers', or a positive finite number"
        )
    return {
        "independent_layers": independent_layers,
        "residual_projection_scale": scale,
        "residual_projection_scale_name": scale_name,
        "zero_residual_projection_biases": zero_biases,
    }


def build_static_text_projection(
    input_dim: int,
    output_dim: int,
    config: dict | str | None = None,
) -> nn.Module:
    if config is None:
        config = {"type": "linear"}
    elif isinstance(config, str):
        config = {"type": config}
    elif not isinstance(config, dict):
        raise ValueError("static-text projection config must be a string or mapping")
    projection_type = config.get("type", "linear")
    if projection_type == "linear":
        return nn.Linear(input_dim, output_dim)
    if projection_type != "mlp":
        raise ValueError(f"unsupported static-text projection type {projection_type!r}")

    activation_types: dict[str, type[nn.Module]] = {
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
    }
    activation = str(config.get("activation", "gelu"))
    if activation not in activation_types:
        raise ValueError(f"unsupported static-text projection activation {activation!r}")
    hidden_dims = config.get("hidden_dims")
    if not isinstance(hidden_dims, list) or not hidden_dims:
        raise ValueError("MLP static-text projection requires non-empty hidden_dims")
    if any(
        not isinstance(width, int) or isinstance(width, bool) or width <= 0
        for width in hidden_dims
    ):
        raise ValueError("MLP static-text projection hidden_dims must be positive integers")
    raw_dropout = config.get("dropout", 0.0)
    if (
        not isinstance(raw_dropout, (int, float))
        or isinstance(raw_dropout, bool)
        or not 0.0 <= float(raw_dropout) < 1.0
    ):
        raise ValueError("MLP static-text projection dropout must be in [0, 1)")
    dropout = float(raw_dropout)
    dimensions = [input_dim, *hidden_dims, output_dim]
    layers: list[nn.Module] = []
    for layer_index, (in_features, out_features) in enumerate(
        zip(dimensions, dimensions[1:])
    ):
        layers.append(nn.Linear(in_features, out_features))
        if layer_index < len(dimensions) - 2:
            layers.append(activation_types[activation]())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def resolve_soft_context_gating(config: dict | bool | None) -> dict[str, object]:
    """Validate the opt-in text-conditioned context-key gating configuration."""
    if config is None or config is False:
        return {"enabled": False}
    if config is True:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("model.soft_context_gating must be a mapping or boolean")
    allowed = {"enabled", "hidden_dim", "activation", "max_abs_bias"}
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(
            f"unknown model.soft_context_gating settings: {unknown}"
        )
    enabled = config.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("model.soft_context_gating.enabled must be a boolean")
    if not enabled:
        return {"enabled": False}
    hidden_dim = config.get("hidden_dim", 64)
    if (
        not isinstance(hidden_dim, int)
        or isinstance(hidden_dim, bool)
        or hidden_dim <= 0
    ):
        raise ValueError(
            "model.soft_context_gating.hidden_dim must be a positive integer"
        )
    activation = str(config.get("activation", "gelu"))
    if activation not in {"gelu", "relu", "silu"}:
        raise ValueError(
            "model.soft_context_gating.activation must be 'gelu', 'relu', or 'silu'"
        )
    max_abs_bias = config.get("max_abs_bias", 4.0)
    if max_abs_bias is not None and (
        not isinstance(max_abs_bias, (int, float))
        or isinstance(max_abs_bias, bool)
        or not math.isfinite(float(max_abs_bias))
        or float(max_abs_bias) <= 0.0
    ):
        raise ValueError(
            "model.soft_context_gating.max_abs_bias must be null or a positive "
            "finite number"
        )
    return {
        "enabled": True,
        "hidden_dim": hidden_dim,
        "activation": activation,
        "max_abs_bias": (
            None if max_abs_bias is None else float(max_abs_bias)
        ),
    }


class TextConditionedContextGate(nn.Module):
    """Produce directional query/context-modality attention-logit biases."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        activation: str,
        max_abs_bias: float | None,
    ) -> None:
        super().__init__()
        activations: dict[str, type[nn.Module]] = {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }

        def make_tower() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                activations[activation](),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.query_tower = make_tower()
        self.context_tower = make_tower()
        # No scalar bias: a shared offset would primarily learn global
        # context-versus-query strength rather than pairwise relevance.
        self.pair_scorer = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.pair_scorer.weight)
        self.max_abs_bias = max_abs_bias

    def forward(
        self,
        text_embeddings: torch.Tensor,
        query_modality: torch.Tensor,
        context_modality: torch.Tensor,
    ) -> torch.Tensor:
        normalized = F.normalize(text_embeddings, p=2.0, dim=-1)
        query_catalog = self.query_tower(normalized)
        context_catalog = self.context_tower(normalized)
        query_features = F.embedding(query_modality, query_catalog)
        # Linear(elementwise_product(query, context)) is exactly this matrix
        # multiplication, without materializing [batch, modalities, hidden_dim].
        weighted_query = query_features * self.pair_scorer.weight
        catalog_biases = weighted_query @ context_catalog.transpose(0, 1)
        if self.max_abs_bias is not None:
            bound = self.max_abs_bias
            catalog_biases = bound * torch.tanh(catalog_biases / bound)
        return torch.gather(catalog_biases, 1, context_modality)


def configured_static_text_model_kwargs(
    model_config: dict,
    modality_names: list[str] | tuple[str, ...],
    *,
    config_path: str | None = None,
    row_metadata_resources: dict | None = None,
) -> tuple[dict, dict]:
    soft_context_gating = resolve_soft_context_gating(
        model_config.get("soft_context_gating")
    )
    configured_mode = model_config.get("modality_representation")
    raw_static_text = model_config.get("static_text")
    static_text_enabled = raw_static_text is not None and raw_static_text is not False
    if isinstance(raw_static_text, dict):
        static_text_enabled = bool(raw_static_text.get("enabled", True))
    if configured_mode is None:
        mode = "id_plus_text" if static_text_enabled else "id"
    else:
        mode = str(configured_mode)
    valid_modes = {"id", "id_plus_text", "text"}
    if mode not in valid_modes:
        raise ValueError(
            "model.modality_representation must be one of "
            f"{sorted(valid_modes)}, got {mode!r}"
        )
    if mode == "id":
        if bool(soft_context_gating["enabled"]):
            raise ValueError(
                "model.soft_context_gating requires a text-based modality "
                "representation"
            )
        if static_text_enabled:
            raise ValueError(
                "model.static_text is enabled but model.modality_representation='id'; "
                "remove or disable static_text for the ID-only baseline"
            )
        return {"modality_representation": mode}, {
            "representation": mode,
            "soft_context_gating": soft_context_gating,
        }
    if raw_static_text is False or (
        isinstance(raw_static_text, dict) and not static_text_enabled
    ):
        raise ValueError(
            f"model.modality_representation={mode!r} requires static_text to be enabled"
        )
    text_model_config = model_config
    if raw_static_text is None:
        text_model_config = dict(model_config)
        text_model_config["static_text"] = {}
    embeddings, settings = load_configured_static_text_embeddings(
        text_model_config,
        modality_names,
        config_path=config_path,
    )
    if embeddings is None:
        raise ValueError(f"model.modality_representation={mode!r} requires static embeddings")
    settings = {
        **settings,
        "representation": mode,
        "soft_context_gating": soft_context_gating,
    }
    kwargs = {
        "modality_representation": mode,
        "static_text_embeddings": embeddings,
        "static_text_gate_init": settings["gate_init"],
        "static_text_projection_config": settings["projection"],
        "soft_context_gating_config": soft_context_gating,
    }
    raw_row_metadata = (
        raw_static_text.get("row_metadata")
        if isinstance(raw_static_text, dict)
        else None
    )
    row_metadata_enabled = raw_row_metadata is not None and raw_row_metadata is not False
    if isinstance(raw_row_metadata, dict):
        row_metadata_enabled = bool(raw_row_metadata.get("enabled", True))
    if row_metadata_enabled:
        if mode != "text":
            raise ValueError("row metadata currently requires modality_representation='text'")
        if settings["projection"].get("type") != "linear":
            raise ValueError("row metadata currently requires a linear static-text projection")
        if row_metadata_resources is None:
            raise ValueError("configured row metadata resources were not loaded by the dataset")
        kwargs.update(
            row_text_embeddings=row_metadata_resources["embeddings"],
            row_text_fallback_ids=row_metadata_resources["fallback_ids"],
            row_numeric_field_ids=row_metadata_resources["numeric_field_ids"],
        )
        settings["row_metadata"] = {
            "cache_path": row_metadata_resources["cache_path"],
            "catalog_path": row_metadata_resources["catalog_path"],
            "embedding_count": int(row_metadata_resources["embeddings"].shape[0]),
            "numeric_width": int(row_metadata_resources["numeric_field_ids"].shape[1]),
            "query": row_metadata_resources.get("query_mode", "static_fallback"),
        }
    return kwargs, settings


class MultimodalTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        value_dim: int,
        head_sizes: dict[str, int],
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        pe_scales: int = 16,
        input_normalization: str = "none",
        geometry_encoding: str = "planar_lat_lon",
        absolute_query_latitude_scope: str = "none",
        instance_centering: bool = True,
        instance_rotation: bool = True,
        dropout: float = 0.1,
        modality_representation: str | None = None,
        static_text_embeddings: torch.Tensor | None = None,
        static_text_gate_init: float = 0.0,
        static_text_projection_config: dict | str | None = None,
        row_text_embeddings: torch.Tensor | None = None,
        row_text_fallback_ids: torch.Tensor | None = None,
        row_numeric_field_ids: torch.Tensor | None = None,
        continuous_decoder: str = "task_specific",
        shared_continuous_names: tuple[str, ...] = (),
        periodic_decoder: str = "task_specific",
        shared_periodic_names: tuple[str, ...] = (),
        categorical_decoder: str = "task_specific",
        shared_categorical_names: tuple[str, ...] = (),
        categorical_candidate_embeddings: dict[str, torch.Tensor] | None = None,
        normalize_projected_categorical_candidates: bool = False,
        categorical_context_encoder: str = "shared_index",
        categorical_context_names: tuple[str, ...] = (),
        separate_periodic_value_embedding: bool = False,
        periodic_context_names: tuple[str, ...] = (),
        value_class_counts: tuple[int, ...] | None = None,
        encoder_initialization: dict | None = None,
        soft_context_gating_config: dict | bool | None = None,
    ):
        super().__init__()
        self.pe_scales = pe_scales
        if input_normalization == "none":
            self.input_norm: nn.Module = nn.Identity()
        elif input_normalization == "rms":
            self.input_norm = nn.RMSNorm(
                d_model, eps=1e-5, elementwise_affine=False
            )
        elif input_normalization == "layer":
            self.input_norm = nn.LayerNorm(
                d_model, eps=1e-5, elementwise_affine=False
            )
        else:
            raise ValueError("input_normalization must be 'none', 'rms', or 'layer'")
        self.input_normalization = input_normalization
        if geometry_encoding not in {"planar_lat_lon", "spherical_log_map"}:
            raise ValueError(
                "geometry_encoding must be 'planar_lat_lon' or "
                "'spherical_log_map'"
            )
        if geometry_encoding == "spherical_log_map" and not instance_centering:
            raise ValueError(
                "spherical_log_map geometry requires instance_centering=true"
            )
        if absolute_query_latitude_scope not in {
            "none",
            "query_token",
            "all_tokens",
        }:
            raise ValueError(
                "absolute_query_latitude_scope must be 'none', 'query_token', "
                "or 'all_tokens'"
            )
        if (
            absolute_query_latitude_scope != "none"
            and geometry_encoding != "spherical_log_map"
        ):
            raise ValueError(
                "absolute query latitude requires "
                "geometry_encoding='spherical_log_map'"
            )
        self.geometry_encoding = geometry_encoding
        self.absolute_query_latitude_scope = absolute_query_latitude_scope
        self.instance_centering = instance_centering
        self.instance_rotation = instance_rotation
        if modality_representation is None:
            modality_representation = (
                "id_plus_text" if static_text_embeddings is not None else "id"
            )
        if modality_representation not in {"id", "id_plus_text", "text"}:
            raise ValueError(
                "modality_representation must be 'id', 'id_plus_text', or 'text'"
            )
        if modality_representation == "id" and static_text_embeddings is not None:
            raise ValueError("ID-only representation cannot receive static_text_embeddings")
        if modality_representation != "id" and static_text_embeddings is None:
            raise ValueError(
                f"{modality_representation!r} representation requires static_text_embeddings"
            )
        self.modality_representation = modality_representation
        self.modality_width = n_features - 3
        self.value_dim = int(value_dim)
        if categorical_context_encoder not in {"shared_index", "candidate_text"}:
            raise ValueError(
                "categorical_context_encoder must be 'shared_index' or "
                "'candidate_text'"
            )
        self.categorical_context_encoder = categorical_context_encoder
        context_names = tuple(categorical_context_names)
        if categorical_context_encoder == "shared_index" and context_names:
            raise ValueError(
                "categorical_context_names require candidate_text context encoding"
            )
        if len(set(context_names)) != len(context_names):
            raise ValueError("categorical_context_names must be unique")
        unknown_context_names = sorted(set(context_names) - set(head_sizes))
        if unknown_context_names:
            raise ValueError(
                "categorical context encoder received unknown modalities: "
                f"{unknown_context_names}"
            )
        if categorical_context_encoder == "candidate_text" and not context_names:
            raise ValueError(
                "candidate_text categorical context encoding requires at least "
                "one modality"
            )
        if (
            categorical_context_encoder == "candidate_text"
            and len(head_sizes) != self.modality_width
        ):
            raise ValueError(
                "candidate_text categorical context encoding requires one output "
                "head per task-vector modality"
            )
        self.categorical_context_names = frozenset(context_names)
        modality_names = tuple(head_sizes)
        categorical_context_mask = torch.as_tensor(
            [name in self.categorical_context_names for name in modality_names],
            dtype=torch.bool,
        )
        self.register_buffer(
            "categorical_context_mask",
            categorical_context_mask,
            persistent=False,
        )
        if not isinstance(separate_periodic_value_embedding, bool):
            raise ValueError("separate_periodic_value_embedding must be a boolean")
        periodic_names = tuple(periodic_context_names)
        if len(set(periodic_names)) != len(periodic_names):
            raise ValueError("periodic_context_names must be unique")
        unknown_periodic_context_names = sorted(
            set(periodic_names) - set(head_sizes)
        )
        if unknown_periodic_context_names:
            raise ValueError(
                "periodic value embedding received unknown modalities: "
                f"{unknown_periodic_context_names}"
            )
        if separate_periodic_value_embedding and not periodic_names:
            raise ValueError(
                "separate periodic value embedding requires at least one modality"
            )
        if not separate_periodic_value_embedding and periodic_names:
            raise ValueError(
                "periodic_context_names require separate_periodic_value_embedding"
            )
        periodic_categorical_overlap = sorted(
            set(periodic_names) & set(context_names)
        )
        if periodic_categorical_overlap:
            raise ValueError(
                "modalities cannot use both periodic and categorical context "
                f"embeddings: {periodic_categorical_overlap}"
            )
        self.separate_periodic_value_embedding = (
            separate_periodic_value_embedding
        )
        self.periodic_context_names = frozenset(periodic_names)
        self.register_buffer(
            "periodic_context_mask",
            torch.as_tensor(
                [name in self.periodic_context_names for name in modality_names],
                dtype=torch.bool,
            ),
            persistent=False,
        )
        if value_class_counts is None and len(head_sizes) == self.modality_width:
            value_class_counts = tuple(head_sizes.values())
        if value_class_counts is not None:
            counts = torch.as_tensor(value_class_counts, dtype=torch.long)
            if counts.shape != (self.modality_width,):
                raise ValueError("value_class_counts must have one entry per modality")
            invalid_large = (counts > value_dim) & ~categorical_context_mask
            if bool((counts <= 0).any()) or bool(invalid_large.any()):
                raise ValueError(
                    "non-categorical value_class_counts must be in [1, value_dim]"
                )
            self.register_buffer("value_class_counts", counts, persistent=False)
        else:
            self.value_class_counts = None
        self.static_text_projection: nn.Module | None = None
        self.static_text_gate: nn.Parameter | None = None
        self.soft_context_gate: TextConditionedContextGate | None = None
        self.soft_context_gating = resolve_soft_context_gating(
            soft_context_gating_config
        )
        self.row_text_enabled = row_text_embeddings is not None
        self.row_numeric_presence_scale: nn.Parameter | None = None
        self.row_numeric_missing_scale: nn.Parameter | None = None

        if pe_scales > 0:
            pe_freqs = (2.0 ** torch.arange(pe_scales)) * torch.pi
            self.register_buffer("pe_freqs", pe_freqs)
            processed_features = 1 + 4 * pe_scales + (n_features - 3)
        else:
            processed_features = n_features

        self.token_embed = nn.Linear(processed_features + value_dim, d_model)
        if absolute_query_latitude_scope == "none":
            self.register_parameter("absolute_query_latitude_weight", None)
        else:
            # Keep the initial function and every legacy parameter initialization
            # unchanged while providing a trainable path for global latitude.
            self.absolute_query_latitude_weight = nn.Parameter(
                torch.zeros(d_model, 2)
            )
        self.periodic_value_embedding: nn.Parameter | None = None
        if self.separate_periodic_value_embedding:
            # Start as an exact copy of the legacy shared value table. The opt-in
            # model therefore begins with the same function and only separates the
            # representations as gradients update the two parameter tables.
            self.periodic_value_embedding = nn.Parameter(
                self.token_embed.weight[:, -value_dim:].detach().T.clone()
            )
        self.query_embed = nn.Parameter(torch.randn(d_model) * 0.02)

        self.encoder_initialization = resolve_encoder_initialization(
            encoder_initialization,
            n_layers=n_layers,
        )

        def make_encoder_layer() -> nn.TransformerEncoderLayer:
            return nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                # PyTorch's fused no-grad encoder path materializes a dense
                # float32 attention matrix for a floating-point key mask. Use
                # an equivalent callable ReLU to keep opt-in soft gating on
                # regular MHA and memory-efficient SDPA during evaluation.
                activation=(
                    _relu_without_fused_encoder_fastpath
                    if bool(self.soft_context_gating["enabled"])
                    else "relu"
                ),
                batch_first=True,
                norm_first=True,
            )

        layer = make_encoder_layer()
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        if self.encoder_initialization["independent_layers"]:
            # TransformerEncoder normally deep-copies one already initialized layer,
            # so every layer starts with exactly equal values. Preserve that legacy
            # behavior by default and replace the clones only when explicitly asked.
            self.encoder.layers = nn.ModuleList(
                [layer, *(make_encoder_layer() for _ in range(1, n_layers))]
            )

        residual_scale = float(
            self.encoder_initialization["residual_projection_scale"]
        )
        zero_residual_biases = bool(
            self.encoder_initialization["zero_residual_projection_biases"]
        )
        if residual_scale != 1.0 or zero_residual_biases:
            with torch.no_grad():
                for encoder_layer in self.encoder.layers:
                    encoder_layer.self_attn.out_proj.weight.mul_(residual_scale)
                    encoder_layer.linear2.weight.mul_(residual_scale)
                    if zero_residual_biases:
                        if encoder_layer.self_attn.out_proj.bias is not None:
                            encoder_layer.self_attn.out_proj.bias.zero_()
                        if encoder_layer.linear2.bias is not None:
                            encoder_layer.linear2.bias.zero_()
        if continuous_decoder not in {"task_specific", "shared_discrete"}:
            raise ValueError(
                "continuous_decoder must be 'task_specific' or 'shared_discrete'"
            )
        self.continuous_decoder = continuous_decoder
        self.head_sizes = dict(head_sizes)
        shared_names = tuple(shared_continuous_names)
        unknown_shared_names = sorted(set(shared_names) - set(head_sizes))
        if unknown_shared_names:
            raise ValueError(
                f"shared continuous decoder received unknown modalities: {unknown_shared_names}"
            )
        if len(set(shared_names)) != len(shared_names):
            raise ValueError("shared continuous decoder modality names must be unique")
        if continuous_decoder == "task_specific" and shared_names:
            raise ValueError(
                "shared_continuous_names must be empty for the task-specific decoder"
            )
        if continuous_decoder == "shared_discrete" and not shared_names:
            raise ValueError(
                "shared_discrete continuous decoder requires at least one modality"
            )
        shared_continuous_sizes = {head_sizes[name] for name in shared_names}
        if len(shared_continuous_sizes) > 1:
            sizes = {name: head_sizes[name] for name in shared_names}
            raise ValueError(
                "shared continuous decoder requires equal class counts, "
                f"got {sizes}"
            )
        self.shared_continuous_names = frozenset(shared_names)
        if periodic_decoder not in {"task_specific", "shared_discrete"}:
            raise ValueError(
                "periodic_decoder must be 'task_specific' or 'shared_discrete'"
            )
        self.periodic_decoder = periodic_decoder
        periodic_names = tuple(shared_periodic_names)
        unknown_periodic_names = sorted(set(periodic_names) - set(head_sizes))
        if unknown_periodic_names:
            raise ValueError(
                "shared periodic decoder received unknown modalities: "
                f"{unknown_periodic_names}"
            )
        if len(set(periodic_names)) != len(periodic_names):
            raise ValueError("shared periodic decoder modality names must be unique")
        if periodic_decoder == "task_specific" and periodic_names:
            raise ValueError(
                "shared_periodic_names must be empty for the task-specific decoder"
            )
        if periodic_decoder == "shared_discrete" and not periodic_names:
            raise ValueError(
                "shared_discrete periodic decoder requires at least one modality"
            )
        overlap = sorted(set(shared_names) & set(periodic_names))
        if overlap:
            raise ValueError(
                f"modalities cannot use both shared decoder families: {overlap}"
            )
        shared_periodic_sizes = {head_sizes[name] for name in periodic_names}
        if len(shared_periodic_sizes) > 1:
            sizes = {name: head_sizes[name] for name in periodic_names}
            raise ValueError(
                "shared periodic decoder requires equal class counts, "
                f"got {sizes}"
            )
        self.shared_periodic_names = frozenset(periodic_names)
        if categorical_decoder not in {"task_specific", "shared_candidate"}:
            raise ValueError(
                "categorical_decoder must be 'task_specific' or 'shared_candidate'"
            )
        self.categorical_decoder = categorical_decoder
        if not isinstance(normalize_projected_categorical_candidates, bool):
            raise ValueError(
                "normalize_projected_categorical_candidates must be a boolean"
            )
        if (
            categorical_decoder == "task_specific"
            and normalize_projected_categorical_candidates
        ):
            raise ValueError(
                "projected categorical candidate normalization requires the "
                "shared_candidate decoder"
            )
        self.normalize_projected_categorical_candidates = (
            normalize_projected_categorical_candidates
        )
        categorical_names = tuple(shared_categorical_names)
        unknown_categorical_names = sorted(set(categorical_names) - set(head_sizes))
        if unknown_categorical_names:
            raise ValueError(
                "shared categorical decoder received unknown modalities: "
                f"{unknown_categorical_names}"
            )
        if len(set(categorical_names)) != len(categorical_names):
            raise ValueError("shared categorical decoder modality names must be unique")
        if categorical_decoder == "task_specific" and categorical_names:
            raise ValueError(
                "shared_categorical_names must be empty for the task-specific decoder"
            )
        if categorical_decoder == "shared_candidate" and not categorical_names:
            raise ValueError(
                "shared_candidate categorical decoder requires at least one modality"
            )
        categorical_overlap = sorted(
            set(categorical_names) & (set(shared_names) | set(periodic_names))
        )
        if categorical_overlap:
            raise ValueError(
                "modalities cannot use multiple shared decoder families: "
                f"{categorical_overlap}"
            )
        self.shared_categorical_names = frozenset(categorical_names)
        all_shared_names = (
            self.shared_continuous_names
            | self.shared_periodic_names
            | self.shared_categorical_names
        )
        candidate_heads = {
            name: nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, n_classes)
            )
            for name, n_classes in head_sizes.items()
        }
        self.heads = nn.ModuleDict(
            {
                name: head
                for name, head in candidate_heads.items()
                if name not in all_shared_names
            }
        )
        self.shared_continuous_head: nn.Module | None = None
        self.shared_periodic_head: nn.Module | None = None
        self.shared_categorical_query_projection: nn.Module | None = None
        self.shared_categorical_candidate_projection: nn.Module | None = None
        self.categorical_context_projection: nn.Module | None = None
        self.categorical_candidate_slices: dict[str, slice] = {}
        self.categorical_candidate_scale = (
            1.0
            if self.normalize_projected_categorical_candidates
            else math.sqrt(d_model)
        )

        # Initialize representation-specific parameters after every shared parameter so
        # matched seeds give the ablation arms identical shared model initialization.
        if static_text_embeddings is not None:
            embeddings = torch.as_tensor(static_text_embeddings, dtype=torch.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
                raise ValueError("static_text_embeddings must have shape [modalities, embedding_dim]")
            if embeddings.shape[0] != self.modality_width:
                raise ValueError(
                    "static-text modality count must match the task-vector width: "
                    f"{embeddings.shape[0]} != {self.modality_width}"
                )
            if not torch.isfinite(embeddings).all():
                raise ValueError("static_text_embeddings must be finite")
            self.register_buffer("static_text_embeddings", embeddings, persistent=False)
            self.static_text_projection = build_static_text_projection(
                embeddings.shape[1],
                d_model,
                static_text_projection_config,
            )
            if self.modality_representation == "id_plus_text":
                self.static_text_gate = nn.Parameter(
                    torch.tensor(float(static_text_gate_init), dtype=torch.float32)
                )
            if bool(self.soft_context_gating["enabled"]):
                self.soft_context_gate = TextConditionedContextGate(
                    embedding_dim=embeddings.shape[1],
                    hidden_dim=int(self.soft_context_gating["hidden_dim"]),
                    activation=str(self.soft_context_gating["activation"]),
                    max_abs_bias=self.soft_context_gating["max_abs_bias"],
                )
        else:
            self.static_text_embeddings = None
            if bool(self.soft_context_gating["enabled"]):
                raise ValueError(
                    "soft context gating requires frozen static text embeddings"
                )

        if row_text_embeddings is not None:
            if self.modality_representation != "text" or self.static_text_projection is None:
                raise ValueError("row text embeddings require text-only static conditioning")
            row_embeddings = torch.as_tensor(row_text_embeddings, dtype=torch.float32)
            if row_embeddings.ndim != 2 or row_embeddings.shape[1] != embeddings.shape[1]:
                raise ValueError("row text embeddings must match the static embedding dimension")
            fallback_ids = torch.as_tensor(row_text_fallback_ids, dtype=torch.long)
            numeric_field_ids = torch.as_tensor(row_numeric_field_ids, dtype=torch.long)
            if fallback_ids.shape != (self.modality_width,):
                raise ValueError("row text fallback IDs must have one entry per modality")
            if numeric_field_ids.ndim != 2 or numeric_field_ids.shape[0] != self.modality_width:
                raise ValueError("numeric row-metadata field IDs must align with modalities")
            if fallback_ids.min() < 0 or fallback_ids.max() >= row_embeddings.shape[0]:
                raise ValueError("row text fallback IDs are out of range")
            valid_numeric_ids = numeric_field_ids[numeric_field_ids >= 0]
            if valid_numeric_ids.numel() and valid_numeric_ids.max() >= row_embeddings.shape[0]:
                raise ValueError("numeric row-metadata field IDs are out of range")
            self.register_buffer("row_text_embeddings", row_embeddings, persistent=False)
            self.register_buffer("row_text_fallback_ids", fallback_ids, persistent=False)
            self.register_buffer("row_numeric_field_ids", numeric_field_ids, persistent=False)
            self.row_numeric_presence_scale = nn.Parameter(torch.tensor(0.0))
            self.row_numeric_missing_scale = nn.Parameter(torch.tensor(0.0))
        else:
            self.row_text_embeddings = None
            self.row_text_fallback_ids = None
            self.row_numeric_field_ids = None

        # Preserve the legacy RNG sequence for every existing shared parameter so
        # seed-matched task-specific and shared-decoder runs are comparable.
        if shared_continuous_sizes:
            self.shared_continuous_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, shared_continuous_sizes.pop()),
            )
        if shared_periodic_sizes:
            self.shared_periodic_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, shared_periodic_sizes.pop()),
            )
        candidate_names = tuple(
            name
            for name in head_sizes
            if name in self.shared_categorical_names
            or name in self.categorical_context_names
        )
        if candidate_names:
            if categorical_candidate_embeddings is None:
                raise ValueError(
                    "categorical candidate embeddings are required by the configured "
                    "decoder or context encoder"
                )
            if set(categorical_candidate_embeddings) != set(candidate_names):
                missing = sorted(
                    set(candidate_names) - set(categorical_candidate_embeddings)
                )
                extra = sorted(
                    set(categorical_candidate_embeddings) - set(candidate_names)
                )
                raise ValueError(
                    "categorical candidate embedding names do not match configured "
                    f"modalities: missing={missing}, extra={extra}"
                )
            candidates = []
            embedding_dim: int | None = None
            offset = 0
            context_offsets = torch.full(
                (self.modality_width,), -1, dtype=torch.long
            )
            for name in candidate_names:
                values = torch.as_tensor(
                    categorical_candidate_embeddings[name], dtype=torch.float32
                )
                if values.ndim != 2 or values.shape[0] != head_sizes[name]:
                    raise ValueError(
                        f"{name}: candidate embeddings must have shape "
                        f"[{head_sizes[name]}, embedding_dim]"
                    )
                if values.shape[1] == 0 or not torch.isfinite(values).all():
                    raise ValueError(f"{name}: candidate embeddings must be finite")
                if embedding_dim is None:
                    embedding_dim = values.shape[1]
                elif values.shape[1] != embedding_dim:
                    raise ValueError(
                        "all categorical candidate embeddings must have equal width"
                    )
                next_offset = offset + values.shape[0]
                self.categorical_candidate_slices[name] = slice(offset, next_offset)
                if name in self.categorical_context_names:
                    context_offsets[modality_names.index(name)] = offset
                candidates.append(values)
                offset = next_offset
            assert embedding_dim is not None
            self.register_buffer(
                "categorical_candidate_embeddings",
                torch.cat(candidates, dim=0),
                persistent=False,
            )
            self.register_buffer(
                "categorical_context_offsets",
                context_offsets,
                persistent=False,
            )
        else:
            self.categorical_candidate_embeddings = None
            self.register_buffer(
                "categorical_context_offsets",
                torch.full((self.modality_width,), -1, dtype=torch.long),
                persistent=False,
            )

        if categorical_names:
            self.shared_categorical_query_projection = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, d_model, bias=False)
            )
            self.shared_categorical_candidate_projection = nn.Linear(
                embedding_dim, d_model, bias=False
            )
        elif categorical_candidate_embeddings and not candidate_names:
            raise ValueError(
                "categorical candidate embeddings were provided but are unused"
            )
        if self.categorical_context_encoder == "candidate_text":
            self.categorical_context_projection = nn.Linear(
                embedding_dim, d_model, bias=False
            )

    def _apply_geometry(
        self,
        x_context: torch.Tensor,
        x_query: torch.Tensor,
        context_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.geometry_encoding == "spherical_log_map":
            return self._apply_spherical_log_map_geometry(
                x_context, x_query, context_valid
            )

        geo = x_context[..., :3]
        rest = x_context[..., 3:]
        query_geo = x_query[..., :3]
        query_rest = x_query[..., 3:]

        if self.instance_centering:
            if context_valid is None:
                centroid = geo.mean(dim=1, keepdim=True)
            else:
                weights = context_valid.to(dtype=geo.dtype).unsqueeze(-1)
                centroid = (geo * weights).sum(dim=1, keepdim=True) / weights.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
            geo = geo - centroid
            query_geo = query_geo - centroid.squeeze(1)

        if self.instance_rotation and self.training:
            theta = torch.rand(x_context.shape[0], device=x_context.device) * 2.0 * torch.pi
            cos_t = torch.cos(theta).unsqueeze(1)
            sin_t = torch.sin(theta).unsqueeze(1)

            lat = geo[..., 1]
            lon = geo[..., 2]
            geo = torch.stack(
                [
                    geo[..., 0],
                    lat * cos_t - lon * sin_t,
                    lat * sin_t + lon * cos_t,
                ],
                dim=-1,
            )

            q_lat = query_geo[..., 1]
            q_lon = query_geo[..., 2]
            query_geo = torch.stack(
                [
                    query_geo[..., 0],
                    q_lat * cos_t.squeeze(1) - q_lon * sin_t.squeeze(1),
                    q_lat * sin_t.squeeze(1) + q_lon * cos_t.squeeze(1),
                ],
                dim=-1,
            )

        x_context = torch.cat([geo, rest], dim=-1)
        x_query = torch.cat([query_geo, query_rest], dim=-1)
        return x_context, x_query

    @staticmethod
    def _spherical_log_map(
        lat_lon: torch.Tensor,
        center_lat_lon: torch.Tensor,
    ) -> torch.Tensor:
        """Project spherical positions to the center's east-north tangent plane.

        This is the unit-sphere azimuthal-equidistant projection (the Riemannian
        logarithmic map).  The Euclidean radius of each result is its
        great-circle angular distance from ``center_lat_lon``.
        """
        latitude, longitude = lat_lon.unbind(dim=-1)
        center_latitude, center_longitude = center_lat_lon.unbind(dim=-1)
        longitude_delta = longitude - center_longitude

        sin_latitude = torch.sin(latitude)
        cos_latitude = torch.cos(latitude)
        sin_center_latitude = torch.sin(center_latitude)
        cos_center_latitude = torch.cos(center_latitude)
        sin_longitude_delta = torch.sin(longitude_delta)
        cos_longitude_delta = torch.cos(longitude_delta)

        # Components of the target direction along the center's local east and
        # north axes.  Trigonometric longitude differences make the projection
        # continuous across the antimeridian.
        east = cos_latitude * sin_longitude_delta
        north = (
            cos_center_latitude * sin_latitude
            - sin_center_latitude * cos_latitude * cos_longitude_delta
        )
        cosine_distance = (
            sin_center_latitude * sin_latitude
            + cos_center_latitude * cos_latitude * cos_longitude_delta
        ).clamp(-1.0, 1.0)
        sine_distance = torch.hypot(east, north)
        distance = torch.atan2(sine_distance, cosine_distance)
        scale = torch.where(
            sine_distance > 1.0e-7,
            distance / sine_distance.clamp_min(1.0e-7),
            torch.ones_like(distance),
        )
        coordinates = torch.stack([east * scale, north * scale], dim=-1)

        # Azimuth is mathematically undefined at the exact antipode.  Choose a
        # deterministic eastward representative with the correct distance pi.
        antipodal = (sine_distance <= 1.0e-7) & (cosine_distance < 0.0)
        antipodal_coordinates = torch.stack(
            [torch.full_like(distance, torch.pi), torch.zeros_like(distance)],
            dim=-1,
        )
        return torch.where(
            antipodal.unsqueeze(-1), antipodal_coordinates, coordinates
        )

    def _apply_spherical_log_map_geometry(
        self,
        x_context: torch.Tensor,
        x_query: torch.Tensor,
        context_valid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        depth = x_context[..., 0:1]
        query_depth = x_query[..., 0:1]
        if context_valid is None:
            depth_centroid = depth.mean(dim=1, keepdim=True)
        else:
            weights = context_valid.to(dtype=depth.dtype).unsqueeze(-1)
            depth_centroid = (depth * weights).sum(dim=1, keepdim=True) / weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        depth = depth - depth_centroid
        query_depth = query_depth - depth_centroid.squeeze(1)

        # Center horizontal geometry on the prediction location.  This removes
        # dependence on a sampled context centroid and maps the query itself to
        # the tangent-plane origin.
        center_lat_lon = x_query[..., 1:3]
        coordinates = self._spherical_log_map(
            x_context[..., 1:3], center_lat_lon.unsqueeze(1)
        )
        query_coordinates = self._spherical_log_map(
            center_lat_lon, center_lat_lon
        )

        if self.instance_rotation and self.training:
            theta = (
                torch.rand(x_context.shape[0], device=x_context.device)
                * 2.0
                * torch.pi
            )
            cos_t = torch.cos(theta).unsqueeze(1)
            sin_t = torch.sin(theta).unsqueeze(1)
            east, north = coordinates.unbind(dim=-1)
            coordinates = torch.stack(
                [east * cos_t - north * sin_t, east * sin_t + north * cos_t],
                dim=-1,
            )
            query_east, query_north = query_coordinates.unbind(dim=-1)
            query_coordinates = torch.stack(
                [
                    query_east * cos_t.squeeze(1)
                    - query_north * sin_t.squeeze(1),
                    query_east * sin_t.squeeze(1)
                    + query_north * cos_t.squeeze(1),
                ],
                dim=-1,
            )

        return (
            torch.cat([depth, coordinates, x_context[..., 3:]], dim=-1),
            torch.cat([query_depth, query_coordinates, x_query[..., 3:]], dim=-1),
        )

    def _score_categorical_candidates(
        self,
        query: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        if self.normalize_projected_categorical_candidates:
            candidates = F.normalize(candidates, p=2.0, dim=-1)
        return (query @ candidates.transpose(0, 1)) / self.categorical_candidate_scale

    def _apply_pe(self, x: torch.Tensor) -> torch.Tensor:
        if self.pe_scales <= 0:
            return x
        depth = x[..., 0:1]
        coords = x[..., 1:3]
        rest = x[..., 3:]
        arg = coords.unsqueeze(-1) * self.pe_freqs
        encoded = torch.stack([torch.sin(arg), torch.cos(arg)], dim=-1)
        encoded = encoded.permute(0, 1, 3, 2, 4).flatten(start_dim=2)
        return torch.cat([depth, encoded, rest], dim=-1)

    def _embed_tokens(
        self,
        x_context: torch.Tensor,
        y_context: torch.Tensor,
        x_query: torch.Tensor,
        context_row_text_ids: torch.Tensor | None = None,
        query_row_text_ids: torch.Tensor | None = None,
        context_row_numeric: torch.Tensor | None = None,
        query_row_numeric: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed processed context and query features into one token sequence."""
        feature_width = x_context.shape[-1]
        feature_weight = self.token_embed.weight[:, :feature_width]
        if self.static_text_projection is not None:
            assert self.static_text_embeddings is not None
            modality_width = self.static_text_embeddings.shape[0]
            if modality_width > feature_width:
                raise ValueError("static-text modality count exceeds processed feature width")
            projected = self.static_text_projection(self.static_text_embeddings)
            if self.row_text_enabled:
                modality_weight = torch.zeros_like(feature_weight[:, -modality_width:])
            elif self.modality_representation == "id_plus_text":
                assert self.static_text_gate is not None
                modality_weight = feature_weight[:, -modality_width:] + (
                    torch.tanh(self.static_text_gate).to(projected.dtype) * projected
                ).T
            else:
                modality_weight = projected.T
            feature_weight = torch.cat(
                [
                    feature_weight[:, :-modality_width],
                    modality_weight,
                ],
                dim=1,
            )
        if y_context.dtype.is_floating_point and y_context.ndim == x_context.ndim:
            if self.categorical_context_encoder == "candidate_text":
                raise ValueError(
                    "candidate_text categorical context encoding requires sparse "
                    "scalar context values"
                )
            query_y = torch.zeros(
                x_query.shape[0],
                y_context.shape[-1],
                device=x_query.device,
                dtype=y_context.dtype,
            )
            data_tokens = torch.cat([x_context, y_context], dim=-1)
            query_token = torch.cat([x_query, query_y], dim=-1).unsqueeze(1)
            tokens = torch.cat([data_tokens, query_token], dim=1)
            combined_weight = torch.cat(
                [feature_weight, self.token_embed.weight[:, feature_width:]], dim=1
            )
            hidden = F.linear(tokens, combined_weight, self.token_embed.bias)
            if self.periodic_value_embedding is not None:
                context_modality = x_context[
                    ..., -self.modality_width :
                ].argmax(dim=-1)
                periodic_context = self.periodic_context_mask[context_modality]
                legacy_value_hidden = F.linear(
                    y_context,
                    self.token_embed.weight[:, feature_width:],
                    None,
                )
                periodic_value_hidden = F.linear(
                    y_context,
                    self.periodic_value_embedding.T,
                    None,
                )
                value_delta = torch.where(
                    periodic_context.unsqueeze(-1),
                    periodic_value_hidden - legacy_value_hidden,
                    torch.zeros_like(legacy_value_hidden),
                )
                hidden = torch.cat(
                    [hidden[:, :-1] + value_delta, hidden[:, -1:]],
                    dim=1,
                )
        else:
            value_weight = self.token_embed.weight[:, feature_width:]
            data_hidden = F.linear(x_context, feature_weight, None)
            context_modality = x_context[
                ..., -self.modality_width :
            ].argmax(dim=-1)
            categorical_context = (
                self.categorical_context_mask[context_modality]
                if self.categorical_context_encoder == "candidate_text"
                else None
            )
            if y_context.dtype.is_floating_point:
                coordinates = y_context.clamp_min(0)
                if self.categorical_context_encoder == "candidate_text":
                    assert categorical_context is not None
                    coordinates = torch.where(
                        categorical_context,
                        torch.zeros_like(coordinates),
                        coordinates,
                    )
                if self.value_class_counts is None:
                    coordinates = coordinates.clamp_max(value_weight.shape[1] - 1)
                coordinate_floor = coordinates.floor()
                lower = coordinate_floor.long()
                upper = coordinates.ceil().long()
                upper_weight = (coordinates - coordinate_floor).unsqueeze(-1)
                if self.value_class_counts is not None:
                    class_counts = self.value_class_counts[context_modality]
                    lower = torch.remainder(lower, class_counts)
                    upper = torch.remainder(upper, class_counts)
                lower_hidden = F.embedding(lower, value_weight.T)
                upper_hidden = F.embedding(upper, value_weight.T)
                value_hidden = torch.lerp(lower_hidden, upper_hidden, upper_weight)
                if self.periodic_value_embedding is not None:
                    periodic_context = self.periodic_context_mask[context_modality]
                    periodic_lower_hidden = F.embedding(
                        lower, self.periodic_value_embedding
                    )
                    periodic_upper_hidden = F.embedding(
                        upper, self.periodic_value_embedding
                    )
                    periodic_hidden = torch.lerp(
                        periodic_lower_hidden,
                        periodic_upper_hidden,
                        upper_weight,
                    )
                    value_hidden = torch.where(
                        periodic_context.unsqueeze(-1),
                        periodic_hidden,
                        value_hidden,
                    )
            else:
                continuous_ids = y_context.clamp_min(0).long()
                if self.categorical_context_encoder == "candidate_text":
                    assert categorical_context is not None
                    continuous_ids = torch.where(
                        categorical_context,
                        torch.zeros_like(continuous_ids),
                        continuous_ids,
                    )
                value_hidden = F.embedding(continuous_ids, value_weight.T)
                if self.periodic_value_embedding is not None:
                    periodic_context = self.periodic_context_mask[context_modality]
                    periodic_hidden = F.embedding(
                        continuous_ids, self.periodic_value_embedding
                    )
                    value_hidden = torch.where(
                        periodic_context.unsqueeze(-1),
                        periodic_hidden,
                        value_hidden,
                    )
            if self.categorical_context_encoder == "candidate_text":
                assert self.categorical_context_projection is not None
                assert self.categorical_candidate_embeddings is not None
                assert categorical_context is not None
                projected_candidates = F.normalize(
                    self.categorical_context_projection(
                        self.categorical_candidate_embeddings
                    ),
                    p=2.0,
                    dim=-1,
                )
                local_category = y_context.clamp_min(0).long()
                candidate_ids = (
                    self.categorical_context_offsets[context_modality]
                    + local_category
                ).clamp_min(0)
                # Continuous tokens do not index the categorical vocabulary.
                # Mask before embedding: torch.where below still evaluates
                # both branches, even when this token is continuous.
                candidate_ids = torch.where(
                    categorical_context,
                    candidate_ids,
                    torch.zeros_like(candidate_ids),
                )
                categorical_hidden = F.embedding(
                    candidate_ids, projected_candidates
                )
                value_hidden = torch.where(
                    categorical_context.unsqueeze(-1),
                    categorical_hidden,
                    value_hidden,
                )
            data_hidden = data_hidden + value_hidden.to(dtype=data_hidden.dtype)
            data_hidden = data_hidden + self.token_embed.bias.to(dtype=data_hidden.dtype)
            query_hidden = F.linear(x_query, feature_weight, self.token_embed.bias).unsqueeze(1)
            hidden = torch.cat([data_hidden, query_hidden], dim=1)
        if self.row_text_enabled:
            hidden = hidden + self._row_metadata_hidden(
                x_context,
                x_query,
                context_row_text_ids,
                query_row_text_ids,
                context_row_numeric,
                query_row_numeric,
            ).to(dtype=hidden.dtype)
        hidden[:, -1] = hidden[:, -1] + self.query_embed
        return hidden

    def _apply_absolute_query_latitude(
        self,
        hidden: torch.Tensor,
        query_latitude: torch.Tensor,
    ) -> torch.Tensor:
        if self.absolute_query_latitude_weight is None:
            return hidden
        latitude_code = torch.stack(
            [torch.sin(query_latitude), torch.cos(query_latitude)], dim=-1
        )
        latitude_hidden = F.linear(
            latitude_code.to(dtype=hidden.dtype),
            self.absolute_query_latitude_weight,
        )
        if self.absolute_query_latitude_scope == "all_tokens":
            return hidden + latitude_hidden.unsqueeze(1)
        conditioned = hidden.clone()
        conditioned[:, -1] = conditioned[:, -1] + latitude_hidden
        return conditioned

    def _project_cached_row_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        assert self.row_text_embeddings is not None
        assert self.static_text_projection is not None
        flat_ids = ids.reshape(-1)
        valid = flat_ids >= 0
        if valid.any():
            if flat_ids[valid].max() >= self.row_text_embeddings.shape[0]:
                raise ValueError("row text embedding ID is out of range")
            unique_ids, inverse = torch.unique(flat_ids[valid], return_inverse=True)
            projected = self.static_text_projection(self.row_text_embeddings[unique_ids])
            table = torch.cat([projected.new_zeros((1, projected.shape[1])), projected], dim=0)
            local_ids = torch.zeros_like(flat_ids)
            local_ids[valid] = inverse + 1
            return F.embedding(local_ids, table).reshape(*ids.shape, projected.shape[1])
        return self.token_embed.weight.new_zeros((*ids.shape, self.token_embed.out_features))

    def _row_metadata_hidden(
        self,
        x_context: torch.Tensor,
        x_query: torch.Tensor,
        context_row_text_ids: torch.Tensor | None,
        query_row_text_ids: torch.Tensor | None,
        context_row_numeric: torch.Tensor | None,
        query_row_numeric: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.row_text_fallback_ids is not None
        context_modality = x_context[..., -self.modality_width :].argmax(dim=-1)
        query_modality = x_query[..., -self.modality_width :].argmax(dim=-1)
        if context_row_text_ids is None:
            context_row_text_ids = self.row_text_fallback_ids[context_modality]
        if query_row_text_ids is None:
            query_row_text_ids = self.row_text_fallback_ids[query_modality]
        row_ids = torch.cat([context_row_text_ids, query_row_text_ids.unsqueeze(1)], dim=1)
        hidden = self._project_cached_row_embeddings(row_ids)

        assert self.row_numeric_field_ids is not None
        numeric_width = self.row_numeric_field_ids.shape[1]
        if numeric_width == 0:
            return hidden
        if context_row_numeric is None:
            context_row_numeric = x_context.new_full(
                (*context_modality.shape, numeric_width), float("nan")
            )
        if query_row_numeric is None:
            query_row_numeric = x_query.new_full(
                (*query_modality.shape, numeric_width), float("nan")
            )
        numeric = torch.cat([context_row_numeric, query_row_numeric.unsqueeze(1)], dim=1)
        modality = torch.cat([context_modality, query_modality.unsqueeze(1)], dim=1)
        field_ids = self.row_numeric_field_ids[modality]
        field_hidden = self._project_cached_row_embeddings(field_ids)
        present = torch.isfinite(numeric) & (field_ids >= 0)
        field_exists = field_ids >= 0
        assert self.row_numeric_presence_scale is not None
        assert self.row_numeric_missing_scale is not None
        coefficient = torch.where(
            present,
            torch.nan_to_num(numeric) + torch.tanh(self.row_numeric_presence_scale),
            torch.tanh(self.row_numeric_missing_scale).expand_as(numeric),
        )
        coefficient = coefficient * field_exists.to(coefficient.dtype)
        numeric_hidden = (field_hidden * coefficient.unsqueeze(-1)).sum(dim=-2)
        return hidden + numeric_hidden / max(1.0, numeric_width**0.5)

    def forward(
        self,
        x_context: torch.Tensor,
        y_context: torch.Tensor,
        x_query: torch.Tensor,
        context_valid: torch.Tensor | None = None,
        output_names: tuple[str, ...] | None = None,
        apply_padding_mask: bool = True,
        context_row_text_ids: torch.Tensor | None = None,
        query_row_text_ids: torch.Tensor | None = None,
        context_row_numeric: torch.Tensor | None = None,
        query_row_numeric: torch.Tensor | None = None,
        geometry_rotation_radians: float | None = None,
    ) -> dict[str, torch.Tensor]:
        query_latitude = x_query[..., 1]
        x_context, x_query = self._apply_geometry(x_context, x_query, context_valid)
        if geometry_rotation_radians is not None:
            if self.training or self.geometry_encoding != "spherical_log_map":
                raise ValueError("Explicit inference rotation requires eval mode and spherical_log_map geometry")
            # Rotate the query-centered tangent plane, exactly where training
            # augmentation acts, before the sinusoidal positional encoding.
            # Absolute latitude, depths, values and row metadata stay unchanged.
            angle = x_context.new_tensor(geometry_rotation_radians)
            cosine, sine = torch.cos(angle), torch.sin(angle)
            def rotate(features):
                east, north = features[..., 1], features[..., 2]
                return torch.cat((features[..., :1],
                    torch.stack((east*cosine - north*sine, east*sine + north*cosine), dim=-1),
                    features[..., 3:]), dim=-1)
            x_context, x_query = rotate(x_context), rotate(x_query)
        x_context = self._apply_pe(x_context)
        x_query = self._apply_pe(x_query.unsqueeze(1)).squeeze(1)
        hidden = self._embed_tokens(
            x_context,
            y_context,
            x_query,
            context_row_text_ids,
            query_row_text_ids,
            context_row_numeric,
            query_row_numeric,
        )
        hidden = self._apply_absolute_query_latitude(hidden, query_latitude)
        hidden = self.input_norm(hidden)
        padding_mask = None
        if self.soft_context_gate is not None:
            assert self.static_text_embeddings is not None
            context_modality = x_context[
                ..., -self.modality_width :
            ].argmax(dim=-1)
            query_modality = x_query[
                ..., -self.modality_width :
            ].argmax(dim=-1)
            context_bias = self.soft_context_gate(
                self.static_text_embeddings,
                query_modality,
                context_modality,
            ).to(dtype=hidden.dtype)
            if context_valid is not None and apply_padding_mask:
                context_bias = context_bias.masked_fill(
                    ~context_valid.bool(), float("-inf")
                )
            query_bias = torch.zeros(
                (context_bias.shape[0], 1),
                dtype=context_bias.dtype,
                device=context_bias.device,
            )
            padding_mask = torch.cat([context_bias, query_bias], dim=1)
        elif context_valid is not None and apply_padding_mask:
            query_valid = torch.ones(
                (context_valid.shape[0], 1),
                dtype=torch.bool,
                device=context_valid.device,
            )
            padding_mask = ~torch.cat([context_valid.bool(), query_valid], dim=1)
        encoded = self.encoder(hidden, src_key_padding_mask=padding_mask)
        query_hidden = encoded[:, -1]
        requested_names = tuple(self.head_sizes) if output_names is None else output_names
        unknown_output_names = sorted(set(requested_names) - set(self.head_sizes))
        if unknown_output_names:
            raise KeyError(f"unknown output modalities: {unknown_output_names}")
        outputs = {
            name: self.heads[name](query_hidden)
            for name in requested_names
            if name not in self.shared_continuous_names
            and name not in self.shared_periodic_names
            and name not in self.shared_categorical_names
        }
        shared_continuous_requested = [
            name for name in requested_names if name in self.shared_continuous_names
        ]
        if shared_continuous_requested:
            assert self.shared_continuous_head is not None
            shared_logits = self.shared_continuous_head(query_hidden)
            outputs.update(
                {name: shared_logits for name in shared_continuous_requested}
            )
        shared_periodic_requested = [
            name for name in requested_names if name in self.shared_periodic_names
        ]
        if shared_periodic_requested:
            assert self.shared_periodic_head is not None
            shared_logits = self.shared_periodic_head(query_hidden)
            outputs.update({name: shared_logits for name in shared_periodic_requested})
        shared_categorical_requested = [
            name for name in requested_names if name in self.shared_categorical_names
        ]
        if shared_categorical_requested:
            assert self.shared_categorical_query_projection is not None
            assert self.shared_categorical_candidate_projection is not None
            assert self.categorical_candidate_embeddings is not None
            categorical_query = self.shared_categorical_query_projection(query_hidden)
            categorical_candidates = self.shared_categorical_candidate_projection(
                self.categorical_candidate_embeddings
            )
            for name in shared_categorical_requested:
                candidates = categorical_candidates[
                    self.categorical_candidate_slices[name]
                ]
                outputs[name] = self._score_categorical_candidates(
                    categorical_query, candidates
                )
        return {name: outputs[name] for name in requested_names}
