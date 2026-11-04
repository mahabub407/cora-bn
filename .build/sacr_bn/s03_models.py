# %% [markdown]
# ## 10. Standard baseline architecture (E1–E3, A0)
#
# `AutoModel` loads only the pretrained **encoder** of each checkpoint: `ElectraModel` for BanglaBERT (its replaced-token-detection discriminator head is discarded, never used as the classifier), `BertModel` for mBERT, `DistilBertModel` for multilingual DistilBERT. `pooler_output` is not assumed (ELECTRA and DistilBERT have none); every pooled vector is a **masked mean** of the final hidden states:
#
# $$h=\frac{\sum_t m_t H_t}{\sum_t m_t}.$$
#
# The standard classifier applies dropout and one linear layer $\mathbb{R}^d\to\mathbb{R}^5$ (mathematically five independent linear heads), followed by element-wise sigmoid at inference. The hidden size is read from the encoder configuration, so the same code serves all three backbones. New (non-encoder) layers are initialised with $\mathcal{N}(0,0.02^2)$ weights and zero biases, the convention of the BERT family.

# %%
def check_model_inputs(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [batch, seq_len], got shape {tuple(input_ids.shape)}")
    if attention_mask.shape != input_ids.shape:
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} must equal input_ids shape {tuple(input_ids.shape)}")
    if not torch.all(attention_mask.sum(dim=1) > 0):
        raise ValueError("every sequence needs at least one unmasked token")


def masked_mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean of token states over positions where attention_mask == 1. [B, T, d] -> [B, d]."""
    if hidden_states.dim() != 3 or attention_mask.shape != hidden_states.shape[:2]:
        raise ValueError(f"masked_mean_pool expects [B,T,d] states and [B,T] mask, got {tuple(hidden_states.shape)} / {tuple(attention_mask.shape)}")
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def encode(encoder: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Final hidden states H: [batch, seq_len, hidden]."""
    outputs = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    hidden = outputs.last_hidden_state
    if hidden.shape[:2] != input_ids.shape:
        raise RuntimeError(f"encoder returned {tuple(hidden.shape)} for inputs {tuple(input_ids.shape)}")
    return hidden


def init_new_module(module: nn.Module) -> None:
    """BERT-style initialisation for newly added (non-pretrained) layers."""
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            nn.init.normal_(sub.weight, mean=0.0, std=0.02)
            if sub.bias is not None:
                nn.init.zeros_(sub.bias)
        elif isinstance(sub, nn.LayerNorm):
            nn.init.ones_(sub.weight)
            nn.init.zeros_(sub.bias)


def load_pretrained_encoder(backbone: str) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load the official pretrained encoder (no task head). Raises actionable errors; never substitutes a model."""
    get_backbone_config(backbone)  # verifies model identity first
    src = model_source(backbone)
    try:
        loaded = AutoModel.from_pretrained(src["source"], revision=src["revision"], output_loading_info=True)
    except Exception as exc:
        text = str(exc)
        if "torch.load" in text or "weights_only" in text or "torch>=2.6" in text.replace(" ", ""):
            raise RuntimeError(
                f"{src['hub_id']} stores PyTorch .bin weights and this Transformers version refuses torch.load with "
                f"torch {torch.__version__}. Use a Kaggle image with PyTorch >= 2.6, or attach a safetensors copy of the "
                "official weights via MODEL_LOCAL_PATHS. The notebook does not switch models.") from exc
        raise RuntimeError(hub_failure_message(backbone, exc)) from exc
    encoder, info = loaded if isinstance(loaded, tuple) else (loaded, {})
    info = {key: list(value) if isinstance(value, (list, set, tuple)) else value for key, value in (info or {}).items()}
    missing = [k for k in info.get("missing_keys", []) if "pooler" not in k and not k.endswith("position_ids")]
    if missing and not ALLOW_TEST_ONLY_MODELS:
        raise RuntimeError(f"{src['source']}: encoder weights missing from the checkpoint ({missing[:5]} ...). "
                           "The checkpoint is incomplete or not the expected model.")
    summary = {"encoder_class": type(encoder).__name__, "missing_keys": len(info.get("missing_keys", [])),
               "unexpected_keys": len(info.get("unexpected_keys", [])),
               "unexpected_examples": sorted(info.get("unexpected_keys", []))[:6], "source": src}
    return encoder, summary


class StandardMultiLabelClassifier(nn.Module):
    """Encoder -> masked mean pooling -> dropout -> Linear(d, 5). Used for E1, E2, E3 and A0."""

    def __init__(self, encoder: nn.Module, num_labels: int = 5, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(encoder.config.hidden_size)
        self.num_labels = num_labels
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        init_new_module(self.classifier)

    def component_flags(self) -> Dict[str, bool]:
        return {"use_task_attention": False, "use_sarcasm_gate": False, "use_label_relation_attention": False,
                "use_auxiliary_category": False}

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_details: bool = False) -> Dict[str, Any]:
        check_model_inputs(input_ids, attention_mask)
        hidden = encode(self.encoder, input_ids, attention_mask)
        pooled = masked_mean_pool(hidden, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        if logits.shape != (input_ids.shape[0], self.num_labels):
            raise RuntimeError(f"logits shape {tuple(logits.shape)} != ({input_ids.shape[0]}, {self.num_labels})")
        outputs = {"logits": logits, "category_logits": None, "sarcasm_prelim_logits": None}
        if return_details:
            outputs["pooled"] = pooled
        return outputs

# %% [markdown]
# ## 11. Task-specific attention (Module B)
#
# Five trainable query vectors $q_k\in\mathbb{R}^{d_a}$ attend over the shared token states with an additive key projection:
#
# $$e_{k,t}=\frac{q_k^{\top}\tanh(W_aH_t+b_a)}{\sqrt{d_a}},\qquad \alpha_{k,t}=\frac{\exp(e_{k,t})\,m_t}{\sum_{t'}\exp(e_{k,t'})\,m_{t'}},\qquad z_k=\sum_t\alpha_{k,t}H_t .$$
#
# Padding positions receive exactly zero weight (masked with the dtype's most negative value before the softmax, computed in FP32 for mixed-precision safety). Queries start near zero, so training begins from mean pooling. The module returns $Z\in\mathbb{R}^{B\times5\times d}$ and the attention weights $[B,5,T]$ for analysis.

# %%
class TaskSpecificAttention(nn.Module):
    def __init__(self, hidden_size: int, num_tasks: int = 5, attention_dim: Optional[int] = None):
        super().__init__()
        self.hidden_size, self.num_tasks = hidden_size, num_tasks
        self.attention_dim = attention_dim or hidden_size
        self.key_projection = nn.Linear(hidden_size, self.attention_dim)
        self.task_queries = nn.Parameter(torch.empty(num_tasks, self.attention_dim))
        init_new_module(self.key_projection)
        nn.init.normal_(self.task_queries, mean=0.0, std=0.02)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.dim() != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"TaskSpecificAttention expects [B,T,{self.hidden_size}], got {tuple(hidden_states.shape)}")
        if attention_mask.shape != hidden_states.shape[:2]:
            raise ValueError(f"attention_mask {tuple(attention_mask.shape)} does not match states {tuple(hidden_states.shape[:2])}")
        keys = torch.tanh(self.key_projection(hidden_states))                                     # [B, T, d_a]
        scores = torch.einsum("btd,kd->bkt", keys, self.task_queries.to(keys.dtype)).float()     # [B, K, T]
        scores = scores / math.sqrt(self.attention_dim)
        valid = attention_mask.bool().unsqueeze(1)                                                # [B, 1, T]
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * valid                                           # exact zeros on padding
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        task_repr = torch.einsum("bkt,bth->bkh", weights.to(hidden_states.dtype), hidden_states)  # [B, K, d]
        if task_repr.shape != (hidden_states.shape[0], self.num_tasks, self.hidden_size):
            raise RuntimeError(f"task representation shape {tuple(task_repr.shape)} is wrong")
        return task_repr, weights

# %% [markdown]
# ## 12. Sarcasm-aware adaptive gating (Module C — first proposed contribution)
#
# A **preliminary sarcasm classifier** estimates $p_s=\sigma(w_p^{\top}\,\mathrm{Dropout}(z_s)+b_p)$ from the sarcasm task representation. During training it is supervised with the sarcasm label through an auxiliary loss weighted by `SARCASM_PRELIM_LOSS_WEIGHT` (so $p_s$ is an actual sarcasm-probability estimate); at inference only the *predicted* probability is used — gold labels never enter the forward pass. For every non-sarcasm task $i$:
#
# $$g_i=\sigma\!\left(W_g[z_i;z_s;p_s]+b_g\right)\in(0,1)^d,\qquad \tilde z_i=\operatorname{LN}\!\left(z_i+g_i\odot \mathrm{Dropout}(W_s z_s)\right),\qquad \tilde z_s=z_s .$$
#
# $W_g$, $W_s$ and the LayerNorm are shared across the four target tasks, as in the equation; the gate input differs per task through $z_i$. Nothing hard-codes a sign or a rule such as "sarcasm implies harmless": the vector gate learns per dimension how much sarcasm information each task should absorb, including none. Gate values are returned for analysis.

# %%
class SarcasmAwareGate(nn.Module):
    def __init__(self, hidden_size: int, num_tasks: int = 5, sarcasm_index: int = 0, dropout: float = 0.1):
        super().__init__()
        if not 0 <= sarcasm_index < num_tasks:
            raise ValueError("sarcasm_index out of range")
        self.hidden_size, self.num_tasks, self.sarcasm_index = hidden_size, num_tasks, sarcasm_index
        self.other_tasks = [i for i in range(num_tasks) if i != sarcasm_index]
        self.prelim_dropout = nn.Dropout(dropout)
        self.prelim_sarcasm_classifier = nn.Linear(hidden_size, 1)
        self.gate_projection = nn.Linear(2 * hidden_size + 1, hidden_size)    # W_g, b_g
        self.sarcasm_projection = nn.Linear(hidden_size, hidden_size)         # W_s
        self.injection_dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        init_new_module(self)

    def forward(self, task_repr: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if task_repr.dim() != 3 or task_repr.shape[1:] != (self.num_tasks, self.hidden_size):
            raise ValueError(f"SarcasmAwareGate expects [B,{self.num_tasks},{self.hidden_size}], got {tuple(task_repr.shape)}")
        z_s = task_repr[:, self.sarcasm_index, :]                                        # [B, d]
        prelim_logit = self.prelim_sarcasm_classifier(self.prelim_dropout(z_s)).squeeze(-1)   # [B]
        p_s = torch.sigmoid(prelim_logit.float()).to(task_repr.dtype)                    # predicted, never gold
        z_other = task_repr[:, self.other_tasks, :]                                      # [B, K-1, d]
        z_s_expanded = z_s.unsqueeze(1).expand_as(z_other)
        p_expanded = p_s.view(-1, 1, 1).expand(z_other.shape[0], z_other.shape[1], 1)
        gates = torch.sigmoid(self.gate_projection(torch.cat([z_other, z_s_expanded, p_expanded], dim=-1)))   # [B, K-1, d]
        injection = self.injection_dropout(self.sarcasm_projection(z_s)).unsqueeze(1)                       # [B, 1, d]
        gated_other = self.layer_norm(z_other + gates * injection)
        ordered, j = [], 0
        for k in range(self.num_tasks):
            if k == self.sarcasm_index:
                ordered.append(z_s)
            else:
                ordered.append(gated_other[:, j, :])
                j += 1
        gated = torch.stack(ordered, dim=1)
        return gated, {"sarcasm_prelim_logits": prelim_logit, "sarcasm_probability": p_s, "gates": gates}

# %% [markdown]
# ## 13. Conditional label-relation attention (Module D — second proposed contribution)
#
# Multi-head self-attention over the five (gated) task representations:
#
# $$Q=\tilde ZW_Q,\;K=\tilde ZW_K,\;V=\tilde ZW_V,\qquad A^{(h)}=\operatorname{softmax}\!\left(\frac{Q^{(h)}K^{(h)\top}}{\sqrt{d_k}}+M\right),\qquad r_i=\operatorname{LN}\!\left(\tilde z_i+\mathrm{Dropout}\big(W_O[A V]_i\big)\right).$$
#
# $M$ masks the diagonal with $-\infty$, so the attention term carries information **from the other four tasks only**, while the residual path preserves each task's own representation. Because $Q$ and $K$ are computed from the current meme's representations, the $5\times5$ coefficients are **sample-dependent** — this is not a fixed dataset-wide correlation matrix. The per-head matrices $[B,h,5,5]$ are returned for interpretation.

# %%
class ConditionalLabelRelationAttention(nn.Module):
    def __init__(self, hidden_size: int, num_tasks: int = 5, num_heads: int = 4, dropout: float = 0.1, mask_diagonal: bool = True):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden size {hidden_size} must be divisible by RELATION_ATTENTION_HEADS={num_heads}")
        if mask_diagonal and num_tasks < 2:
            raise ValueError("a masked diagonal needs at least two tasks")
        self.hidden_size, self.num_tasks, self.num_heads = hidden_size, num_tasks, num_heads
        self.head_dim = hidden_size // num_heads
        self.mask_diagonal = mask_diagonal
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.register_buffer("diagonal", torch.eye(num_tasks, dtype=torch.bool), persistent=False)
        init_new_module(self)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        return x.view(batch, self.num_tasks, self.num_heads, self.head_dim).transpose(1, 2)   # [B, h, K, d_k]

    def forward(self, task_repr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if task_repr.dim() != 3 or task_repr.shape[1:] != (self.num_tasks, self.hidden_size):
            raise ValueError(f"ConditionalLabelRelationAttention expects [B,{self.num_tasks},{self.hidden_size}], got {tuple(task_repr.shape)}")
        q, k, v = self._heads(self.query(task_repr)), self._heads(self.key(task_repr)), self._heads(self.value(task_repr))
        scores = torch.matmul(q, k.transpose(-1, -2)).float() / math.sqrt(self.head_dim)          # [B, h, K, K]
        if self.mask_diagonal:
            scores = scores.masked_fill(self.diagonal, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        if self.mask_diagonal:
            attention = attention.masked_fill(self.diagonal, 0.0)
        context = torch.matmul(self.attention_dropout(attention).to(v.dtype), v)                 # [B, h, K, d_k]
        context = context.transpose(1, 2).reshape(task_repr.shape[0], self.num_tasks, self.hidden_size)
        refined = self.layer_norm(task_repr + self.residual_dropout(self.output(context)))
        return refined, attention

# %% [markdown]
# ## 14. Complete SACR-BN architecture
#
# `SACRBNModel` wires Modules A–F together. Each flag removes its component **completely** (the module is not even constructed, so it has no parameters and no hidden influence):
#
# | Flag off | Replacement (documented ablation semantics) |
# |---|---|
# | `use_task_attention` | every task receives the shared masked-mean-pooled vector (hard parameter sharing) |
# | `use_sarcasm_gate` | gated representations = input representations; no preliminary sarcasm classifier and no preliminary loss |
# | `use_label_relation_attention` | refined representations = gated representations |
# | `use_auxiliary_category` | no category head and no category loss (pure training-objective ablation) |
#
# The category head always reads the masked-mean-pooled encoder output, so it needs no category label at inference. Five independent heads `Dropout → Linear(d,1)` produce the logits $[B,5]$; probabilities are element-wise sigmoids.

# %%
class SACRBNModel(nn.Module):
    def __init__(self, encoder: nn.Module, num_labels: int = 5, num_categories: int = 9, sarcasm_index: int = 0,
                 use_task_attention: bool = True, use_sarcasm_gate: bool = True, use_label_relation_attention: bool = True,
                 use_auxiliary_category: bool = True, dropout: float = 0.1, task_attention_dim: Optional[int] = None,
                 relation_heads: int = 4):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(encoder.config.hidden_size)
        self.num_labels, self.num_categories, self.sarcasm_index = num_labels, num_categories, sarcasm_index
        self.flags = {"use_task_attention": bool(use_task_attention), "use_sarcasm_gate": bool(use_sarcasm_gate),
                      "use_label_relation_attention": bool(use_label_relation_attention),
                      "use_auxiliary_category": bool(use_auxiliary_category)}
        if (use_sarcasm_gate or use_label_relation_attention) and not use_task_attention:
            warnings.warn("Gate/relation modules without task-specific attention operate on five identical shared vectors.")
        self.task_attention = TaskSpecificAttention(self.hidden_size, num_labels, task_attention_dim) if use_task_attention else None
        self.sarcasm_gate = SarcasmAwareGate(self.hidden_size, num_labels, sarcasm_index, dropout) if use_sarcasm_gate else None
        self.label_relation = (ConditionalLabelRelationAttention(self.hidden_size, num_labels, relation_heads, dropout)
                               if use_label_relation_attention else None)
        self.prediction_heads = nn.ModuleList([nn.Sequential(nn.Dropout(dropout), nn.Linear(self.hidden_size, 1))
                                               for _ in range(num_labels)])
        self.category_head = (nn.Sequential(nn.Dropout(dropout), nn.Linear(self.hidden_size, num_categories))
                              if use_auxiliary_category else None)
        init_new_module(self.prediction_heads)
        if self.category_head is not None:
            init_new_module(self.category_head)

    def component_flags(self) -> Dict[str, bool]:
        return dict(self.flags)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_details: bool = False) -> Dict[str, Any]:
        check_model_inputs(input_ids, attention_mask)
        batch = input_ids.shape[0]
        hidden = encode(self.encoder, input_ids, attention_mask)                  # Module A: [B, T, d]
        pooled = masked_mean_pool(hidden, attention_mask)                          # [B, d]
        details: Dict[str, Any] = {}
        if self.task_attention is not None:                                        # Module B
            task_repr, details["task_attention"] = self.task_attention(hidden, attention_mask)
        else:
            task_repr = pooled.unsqueeze(1).expand(batch, self.num_labels, self.hidden_size)
        prelim_logits = None
        if self.sarcasm_gate is not None:                                          # Module C
            task_repr, gate_info = self.sarcasm_gate(task_repr)
            prelim_logits = gate_info["sarcasm_prelim_logits"]
            details["gates"], details["sarcasm_probability"] = gate_info["gates"], gate_info["sarcasm_probability"]
        if self.label_relation is not None:                                        # Module D
            task_repr, details["relation_attention"] = self.label_relation(task_repr)
        logits = torch.cat([head(task_repr[:, k, :]) for k, head in enumerate(self.prediction_heads)], dim=-1)   # Module E
        if logits.shape != (batch, self.num_labels):
            raise RuntimeError(f"logits shape {tuple(logits.shape)} != ({batch}, {self.num_labels})")
        category_logits = self.category_head(pooled) if self.category_head is not None else None                 # Module F
        if category_logits is not None and category_logits.shape != (batch, self.num_categories):
            raise RuntimeError(f"category logits shape {tuple(category_logits.shape)} is wrong")
        outputs = {"logits": logits, "category_logits": category_logits, "sarcasm_prelim_logits": prelim_logits}
        if return_details:
            outputs.update(details)
            outputs["task_representations"] = task_repr
        return outputs


def build_model(spec: ExperimentSpec, encoder: nn.Module, dropout: Optional[float] = None) -> nn.Module:
    dropout = DROPOUT if dropout is None else dropout
    if spec.architecture == "standard":
        return StandardMultiLabelClassifier(encoder, num_labels=len(LABEL_COLUMNS), dropout=dropout)
    if spec.architecture == "sacr":
        return SACRBNModel(encoder, num_labels=len(LABEL_COLUMNS), num_categories=len(CATEGORY_NAMES),
                           sarcasm_index=LABEL_COLUMNS.index("sarcasm"), dropout=dropout, task_attention_dim=TASK_ATTENTION_DIM,
                           relation_heads=RELATION_ATTENTION_HEADS, **spec.flags())
    raise ValueError(f"unknown architecture {spec.architecture!r}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    counts = {"total": sum(p.numel() for p in model.parameters()),
              "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "encoder": sum(p.numel() for p in model.encoder.parameters())}
    counts["new_modules"] = counts["total"] - counts["encoder"]
    for name in ["task_attention", "sarcasm_gate", "label_relation", "prediction_heads", "category_head", "classifier"]:
        module = getattr(model, name, None)
        if module is not None:
            counts[name] = sum(p.numel() for p in module.parameters())
    return counts

# %% [markdown]
# ### Architecture self-test with tiny random encoders (no downloads)
#
# Before any GPU time is spent, every architecture variant is instantiated on **tiny randomly initialised** ELECTRA, BERT and DistilBERT encoders (test-only objects, never trained or reported) and checked for: output shapes; zero task-attention weight on padding; zero diagonal and row-stochastic relation attention; invariance of the outputs to extra padding; complete removal of disabled modules; and gradient flow into every enabled module. The test is executed at the end of Section 15, once the loss is defined.

# %%
def tiny_test_encoder(model_type: str) -> nn.Module:
    common = dict(vocab_size=97, max_position_embeddings=64)   # hidden 48 is divisible by 1, 2, 3, 4, 6, 8, 12, 16 heads
    if model_type == "electra":
        config = transformers.ElectraConfig(embedding_size=32, hidden_size=48, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, **common)
    elif model_type == "bert":
        config = transformers.BertConfig(hidden_size=48, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, **common)
    else:
        config = transformers.DistilBertConfig(dim=48, n_layers=1, n_heads=4, hidden_dim=64, **common)
    return AutoModel.from_config(config)


def architecture_self_test() -> pd.DataFrame:
    rows = []
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 97, (3, 9), generator=generator)
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    mask[2, 3:] = 0
    ids = ids.masked_fill(mask == 0, 0)
    padded_ids = torch.cat([ids, torch.zeros(3, 4, dtype=torch.long)], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(3, 4, dtype=torch.long)], dim=1)
    labels = torch.tensor([[1, 0, 1, 0, 1], [0, 1, 0, 0, 0], [1, 1, 0, 1, 1]], dtype=torch.float32)
    categories = torch.tensor([0, 3, -100])
    variants = {exp_id: spec for exp_id, spec in EXPERIMENT_REGISTRY.items() if not spec.alias_of}
    for model_type in ["electra", "bert", "distilbert"]:
        for exp_id, spec in variants.items():
            torch.manual_seed(0)
            model = build_model(spec, tiny_test_encoder(model_type)).eval()
            with torch.no_grad():
                out = model(ids, mask, return_details=True)
                out_padded = model(padded_ids, padded_mask, return_details=True)
            assert out["logits"].shape == (3, 5)
            assert torch.allclose(out["logits"], out_padded["logits"], atol=1e-5), f"{exp_id}/{model_type}: padding changed logits"
            flags = model.component_flags()
            assert (out["category_logits"] is not None) == flags["use_auxiliary_category"]
            assert (out["sarcasm_prelim_logits"] is not None) == flags["use_sarcasm_gate"]
            if flags["use_task_attention"]:
                attn = out_padded["task_attention"]
                assert attn.shape == (3, 5, 13) and torch.all(attn[padded_mask.unsqueeze(1).expand_as(attn) == 0] == 0)
                assert torch.allclose(attn.sum(-1), torch.ones(3, 5), atol=1e-5)
            if flags["use_label_relation_attention"]:
                rel = out["relation_attention"]
                assert rel.shape == (3, RELATION_ATTENTION_HEADS, 5, 5)
                assert torch.all(torch.diagonal(rel, dim1=-2, dim2=-1) == 0) and torch.allclose(rel.sum(-1), torch.ones_like(rel.sum(-1)), atol=1e-5)
            for name in ["task_attention", "sarcasm_gate", "label_relation", "category_head"]:
                key = {"task_attention": "use_task_attention", "sarcasm_gate": "use_sarcasm_gate",
                       "label_relation": "use_label_relation_attention", "category_head": "use_auxiliary_category"}[name]
                if hasattr(model, name):
                    assert (getattr(model, name) is not None) == flags[key], f"{exp_id}: {name} presence does not match flag"
            model.train()
            loss_fn = MultiTaskLoss(spec, pos_weight=torch.ones(5))
            losses = loss_fn(model(ids, mask), labels, categories)
            losses["total"].backward()
            for name in ["task_attention", "sarcasm_gate", "label_relation", "category_head", "prediction_heads", "classifier"]:
                module = getattr(model, name, None)
                if module is not None:
                    grads = [p.grad for p in module.parameters()]
                    assert all(g is not None and torch.isfinite(g).all() for g in grads), f"{exp_id}/{model_type}: no gradient in {name}"
            optimizer = build_optimizer(model, BASE_HYPERPARAMETERS)
            optimizer.step()
            ema = WeightEMA(model, 0.9)
            ema.update(model)
            ema.swap_in(model)
            ema.swap_out(model)
            rows.append({"encoder": model_type, "experiment": exp_id, **flags, "total_loss": float(losses["total"].detach()), "status": "passed"})
    return pd.DataFrame(rows)

# %% [markdown]
# ### Architecture diagram
#
# Programmatic diagram of the implemented model (saved as `fig00_architecture_diagram`).

# %%
def draw_architecture_diagram() -> None:
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COLUMN_IN, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", linewidth=0.8,
                                    edgecolor=color, facecolor=color + "1f"))
        step = h / (len(lines) + 1)
        for i, line in enumerate(lines):
            ax.text(x + w / 2, y + h - step * (i + 1), line, ha="center", va="center", fontsize=6.6, color=INK,
                    fontweight="bold" if i == 0 else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK_SECONDARY, linewidth=0.8))

    box(18, 91, 64, 7, ["Input: Bangla meme text (OCR, bengali_text only)", "model-specific normalizer + tokenizer"], PALETTE["blue"])
    box(18, 77, 64, 11, ["A. Pretrained encoder (AutoModel)", "BanglaBERT | mBERT | multilingual DistilBERT",
                        r"$H \in \mathbb{R}^{B \times T \times d}$, attention mask $m$"], PALETTE["blue"])
    box(1, 61, 55, 11, ["B. Task-specific attention", r"$\alpha_{k,t}=\mathrm{softmax}_t(q_k^{\top}\tanh(W_a H_t)/\sqrt{d_a})$, padding masked",
                        r"$Z=[z_1,\dots,z_5] \in \mathbb{R}^{B \times 5 \times d}$"], PALETTE["aqua"])
    box(1, 43, 55, 14, ["C. Sarcasm-aware adaptive gate", r"$p_s=\sigma(w_p^{\top} z_s)$  (predicted; supervised in training only)",
                        r"$g_i=\sigma(W_g[z_i;\,z_s;\,p_s]+b_g)$", r"$\tilde{z}_i=\mathrm{LN}(z_i+g_i \odot W_s z_s)$,  $\tilde{z}_s=z_s$"],
        PALETTE["orange"])
    box(1, 27, 55, 12, ["D. Conditional label-relation attention", r"$A=\mathrm{softmax}(QK^{\top}/\sqrt{d_k})$, diagonal masked",
                        r"$r_i=\mathrm{LN}(\tilde{z}_i+W_O[AV]_i)$  (sample-dependent)"], PALETTE["magenta"])
    box(1, 11, 55, 12, ["E. Five independent binary heads", "sarcasm | funny | vulgar | violent | hate speech",
                        r"element-wise $\sigma(\cdot)$ (multi-label, no softmax)"], PALETTE["green"])
    box(63, 61, 36, 11, ["Masked mean pooling", "mean of the unmasked token states", r"$h \in \mathbb{R}^{B \times d}$"], PALETTE["violet"])
    box(63, 43, 36, 14, ["F. Auxiliary category head", r"$\mathrm{Linear}(d, 9)$ + softmax", "nine content categories",
                         "(no category label at inference)"], PALETTE["violet"])
    box(63, 11, 36, 28, ["Training objective", r"$\mathcal{L}=\mathrm{mean}_k\,\mathrm{BCE}_k$", r"$+\,\lambda_{c}\,\mathrm{CE}_{9}$",
                         r"$+\,\lambda_{p}\,\mathrm{BCE}(p_s, y_s)$", "weighted BCE: pos_weight =", "train-only neg/pos ratio"], PALETTE["red"])
    arrow(50, 91, 50, 88)
    arrow(38, 77, 28.5, 72.3)
    arrow(62, 77, 81, 72.3)
    arrow(28.5, 61, 28.5, 57.3)
    arrow(28.5, 43, 28.5, 39.3)
    arrow(28.5, 27, 28.5, 23.3)
    arrow(81, 61, 81, 57.3)
    ax.text(28.5, 7.5, "logits [B, 5]  ->  probabilities", ha="center", va="center", fontsize=6.6, color=INK_SECONDARY)
    ax.set_title("SACR-BN architecture (as implemented)", fontsize=9)
    save_figure(fig, "fig00_architecture_diagram", "Programmatic diagram of the implemented SACR-BN architecture")


draw_architecture_diagram()

# %% [markdown]
# ## 15. Loss functions, class-imbalance handling, optimizer and scheduler
#
# **Main loss** — mean of the five per-label binary losses computed in FP32 from logits:
# * `bce`: `BCEWithLogitsLoss`;
# * `weighted_bce`: `BCEWithLogitsLoss(pos_weight)` with $w_k=\min(\mathrm{neg}_k/\mathrm{pos}_k,\ \text{cap})$ computed from the **training partition only**;
# * `asymmetric`: ASL (Ridnik et al., 2021), $\mathcal{L}=-y(1-p)^{\gamma_+}\log p-(1-y)p_m^{\gamma_-}\log(1-p_m)$ with shifted probability $p_m=\max(p-c,0)$, implemented stably via `logsigmoid`.
#
# **Auxiliary losses** — category cross-entropy (`ignore_index=-100` for missing categories) weighted by $\lambda_{\text{cat}}$ when the auxiliary head exists; preliminary-sarcasm loss weighted by $\lambda_p$ when the gate exists (same binary loss family and sarcasm weight as the main sarcasm term).
#
# **Optimisation** — AdamW with separate learning rates for the pretrained encoder and the new modules, **layer-wise learning-rate decay** (encoder block $l$ of $L$ uses $\eta\,\gamma^{L-l}$, embeddings $\eta\,\gamma^{L}$, with $\gamma$ = `LAYERWISE_LR_DECAY`, so general lower-layer features change least), no weight decay for biases/LayerNorm, linear warm-up over `WARMUP_RATIO` of the planned optimizer steps followed by linear decay, gradient accumulation, gradient-norm clipping and CUDA autocast (FP16 with dynamic loss scaling, or BF16 on Ampere+).
#
# **Weight averaging** — an exponential moving average $\bar\theta\leftarrow d\,\bar\theta+(1-d)\,\theta$ of all trainable weights is updated after every optimizer step ($d$ = `EMA_DECAY`, warmed up as $\min(d,\frac{1+t}{10+t})$). Every validation and test evaluation, checkpoint and explanation uses the averaged weights, which are typically more stable than the last iterate on a few thousand examples. Both techniques apply identically to every experiment.

# %%
def compute_pos_weight(train_labels: np.ndarray, cap: Optional[float]) -> pd.DataFrame:
    positives = train_labels.sum(0).astype(float)
    negatives = len(train_labels) - positives
    raw = np.where(positives > 0, negatives / np.maximum(positives, 1), 1.0)
    used = np.minimum(raw, cap) if cap is not None else raw
    return pd.DataFrame({"label": LABEL_COLUMNS, "train_positives": positives.astype(int), "train_negatives": negatives.astype(int),
                         "raw_pos_weight": raw, "used_pos_weight": used, "capped": raw > used + 1e-12})


POS_WEIGHT_TABLE = compute_pos_weight(SPLIT_FRAMES["train"][LABEL_COLUMNS].to_numpy(), POS_WEIGHT_CAP)
POS_WEIGHT = torch.tensor(POS_WEIGHT_TABLE["used_pos_weight"].to_numpy(), dtype=torch.float32)
write_csv(POS_WEIGHT_TABLE, DIRS["configs"] / "pos_weight_training_partition.csv")
display(POS_WEIGHT_TABLE.round(4))


def asymmetric_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma_neg: float, gamma_pos: float,
                                clip: float, eps: float = 1e-8) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    shifted = (probabilities - clip).clamp(min=0.0) if clip > 0 else probabilities
    positive_term = targets * (1 - probabilities).pow(gamma_pos) * F.logsigmoid(logits)
    negative_term = (1 - targets) * shifted.pow(gamma_neg) * torch.log((1 - shifted).clamp(min=eps))
    return -(positive_term + negative_term)


class MultiTaskLoss(nn.Module):
    """L_total = mean_k L_k + lambda_cat * CE (if auxiliary head) + lambda_p * L_prelim (if sarcasm gate)."""

    def __init__(self, spec: ExperimentSpec, pos_weight: torch.Tensor, loss_type: Optional[str] = None):
        super().__init__()
        self.loss_type = loss_type or LOSS_TYPE
        if self.loss_type not in {"bce", "weighted_bce", "asymmetric"}:
            raise ValueError(f"unknown loss type {self.loss_type!r}")
        self.use_category = spec.architecture == "sacr" and spec.use_auxiliary_category
        self.use_prelim = spec.architecture == "sacr" and spec.use_sarcasm_gate
        self.sarcasm_index = LABEL_COLUMNS.index("sarcasm")
        self.register_buffer("pos_weight", pos_weight.detach().clone().float())

    def binary_elementwise(self, logits: torch.Tensor, targets: torch.Tensor, label_index: Optional[int] = None) -> torch.Tensor:
        logits, targets = logits.float(), targets.float()
        if self.loss_type == "bce":
            return F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if self.loss_type == "weighted_bce":
            weight = self.pos_weight if label_index is None else self.pos_weight[label_index:label_index + 1]
            return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight.to(logits.device), reduction="none")
        return asymmetric_loss_with_logits(logits, targets, ASL_GAMMA_NEG, ASL_GAMMA_POS, ASL_CLIP)

    def forward(self, outputs: Dict[str, Any], labels: torch.Tensor, category_labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        if logits.shape != labels.shape:
            raise ValueError(f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} differ")
        per_label = self.binary_elementwise(logits, labels).mean(dim=0)       # [5]
        main = per_label.mean()
        total = main
        zero = main.new_zeros(())
        category = prelim = zero
        if self.use_category:
            if outputs.get("category_logits") is None:
                raise RuntimeError("auxiliary category loss requested but the model returned no category logits")
            valid = category_labels != -100
            if bool(valid.any()):
                category = F.cross_entropy(outputs["category_logits"].float()[valid], category_labels[valid])
            total = total + CATEGORY_LOSS_WEIGHT * category
        if self.use_prelim:
            prelim_logits = outputs.get("sarcasm_prelim_logits")
            if prelim_logits is None:
                raise RuntimeError("sarcasm gate enabled but no preliminary sarcasm logits were returned")
            prelim = self.binary_elementwise(prelim_logits.unsqueeze(-1), labels[:, self.sarcasm_index:self.sarcasm_index + 1],
                                             self.sarcasm_index).mean()
            total = total + SARCASM_PRELIM_LOSS_WEIGHT * prelim
        return {"total": total, "main": main, "per_label": per_label, "category": category, "sarcasm_prelim": prelim}


def encoder_depth(name: str, num_layers: int) -> int:
    """0 = embeddings, 1..L = transformer blocks (ELECTRA/BERT `.layer.i.`, DistilBERT `transformer.layer.i.`), L+1 = above."""
    match = re.search(r"\.layer\.(\d+)\.", name)
    if match:
        return int(match.group(1)) + 1
    return 0 if "embeddings" in name else num_layers + 1


def build_optimizer(model: nn.Module, hp: Optional[Dict[str, Any]] = None) -> torch.optim.Optimizer:
    """AdamW with encoder/new-module learning rates, layer-wise LR decay and no weight decay for biases/LayerNorm."""
    hp = BASE_HYPERPARAMETERS if hp is None else hp
    num_layers = int(model.encoder.config.num_hidden_layers)
    groups: Dict[Tuple[str, bool], Dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = parameter.ndim < 2 or "LayerNorm" in name or "layer_norm" in name
        if name.startswith("encoder."):
            depth = encoder_depth(name, num_layers)
            prefix = f"encoder_d{depth:02d}"
            lr = hp["encoder_learning_rate"] * hp["layerwise_lr_decay"] ** max(0, num_layers - depth)
        else:
            prefix, lr = "head", hp["head_learning_rate"]
        group = groups.setdefault((prefix, no_decay), {"params": [], "lr": lr, "weight_decay": 0.0 if no_decay else hp["weight_decay"],
                                                       "name": f"{prefix}_{'no_decay' if no_decay else 'decay'}"})
        group["params"].append(parameter)
    return torch.optim.AdamW(list(groups.values()), betas=(0.9, 0.999), eps=1e-8)


class WeightEMA:
    """Exponential moving average of trainable weights (FP32 shadow), swapped in for every evaluation."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))   # bias warm-up for the first steps
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(decay).add_(parameter.detach().float(), alpha=1.0 - decay)

    @torch.no_grad()
    def swap_in(self, model: nn.Module) -> None:
        if self.backup is not None:
            raise RuntimeError("EMA weights are already swapped in")
        self.backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.shadow}
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                parameter.copy_(self.shadow[name].to(parameter.dtype))

    @torch.no_grad()
    def swap_out(self, model: nn.Module) -> None:
        if self.backup is None:
            raise RuntimeError("EMA weights are not swapped in")
        for name, parameter in model.named_parameters():
            if name in self.backup:
                parameter.copy_(self.backup[name])
        self.backup = None


def build_linear_warmup_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = int(math.ceil(warmup_ratio * total_steps))

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), warmup_steps


def autocast_context():
    return torch.autocast(device_type="cuda", dtype=AMP_DTYPE) if AMP_DTYPE is not None else contextlib.nullcontext()


def make_grad_scaler():
    enabled = AMP_DTYPE == torch.float16
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


ARCHITECTURE_SELF_TEST = architecture_self_test()
write_csv(ARCHITECTURE_SELF_TEST, DIRS["logs"] / "architecture_self_test.csv", stamp=False)
print(f"Architecture self-test passed for {len(ARCHITECTURE_SELF_TEST)} encoder x variant combinations (tiny random encoders, test-only).")
display(ARCHITECTURE_SELF_TEST.groupby("experiment")[["status"]].agg(lambda s: f"{(s == 'passed').sum()}/{len(s)} passed"))
