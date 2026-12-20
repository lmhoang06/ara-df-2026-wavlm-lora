import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import WavLMModel

_WAVLM_PATCHED = False


def patch_wavlm_attention():
    """Monkey-patch WavLMAttention so LoRA adapters preserve gradient flow."""
    global _WAVLM_PATCHED
    if _WAVLM_PATCHED:
        return

    from transformers.models.wavlm.modeling_wavlm import WavLMAttention

    def get_effective_weight(linear_layer):
        if hasattr(linear_layer, "lora_A") and "default" in linear_layer.lora_A:
            lora_a = linear_layer.lora_A["default"].weight
            lora_b = linear_layer.lora_B["default"].weight
            scaling = linear_layer.scaling["default"]
            return linear_layer.weight + (lora_b @ lora_a) * scaling
        return linear_layer.weight

    def patched_torch_multi_head_self_attention(
        self,
        hidden_states,
        attention_mask=None,
        gated_position_bias=None,
        output_attentions=False,
    ):
        query = key = value = hidden_states.transpose(0, 1)
        key_padding_mask = attention_mask.ne(1) if attention_mask is not None else None
        bias_k = None
        bias_v = None
        add_zero_attn = False

        q_w = get_effective_weight(self.q_proj)
        k_w = get_effective_weight(self.k_proj)
        v_w = get_effective_weight(self.v_proj)
        out_w = get_effective_weight(self.out_proj)

        attn_output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            self.embed_dim,
            self.num_heads,
            torch.empty([0]),
            torch.cat((self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)),
            bias_k,
            bias_v,
            add_zero_attn,
            self.dropout,
            out_w,
            self.out_proj.bias,
            self.training,
            key_padding_mask,
            output_attentions,
            gated_position_bias,
            use_separate_proj_weight=True,
            q_proj_weight=q_w,
            k_proj_weight=k_w,
            v_proj_weight=v_w,
        )

        attn_output = attn_output.transpose(0, 1)
        if attn_weights is not None:
            attn_weights = attn_weights[:, None].broadcast_to(
                attn_weights.shape[:1] + (self.num_heads,) + attn_weights.shape[1:]
            )

        return attn_output, attn_weights

    WavLMAttention.torch_multi_head_self_attention = (
        patched_torch_multi_head_self_attention
    )
    _WAVLM_PATCHED = True


class WavLMFrontend(nn.Module):
    def __init__(self, config):
        super().__init__()
        patch_wavlm_attention()

        wavlm_cfg = config["model"]["wavlm"]
        model_name = wavlm_cfg["pretrained_model_name_or_path"]
        self.layer_selection = wavlm_cfg.get("layer_selection", "weighted_sum")

        from_pretrained_kwargs = {
            "mask_time_prob": wavlm_cfg.get("mask_time_prob", 0.05),
            "mask_feature_prob": wavlm_cfg.get("mask_feature_prob", 0.05),
        }
        if "layerdrop" in wavlm_cfg and wavlm_cfg["layerdrop"] is not None:
            from_pretrained_kwargs["layerdrop"] = wavlm_cfg["layerdrop"]

        self.wavlm = WavLMModel.from_pretrained(model_name, **from_pretrained_kwargs)

        if self.layer_selection == "weighted_sum":
            self.num_layers = self.wavlm.config.num_hidden_layers + 1
            self.layer_weights = nn.Parameter(torch.ones(self.num_layers))
            self.layer_drop_prob = wavlm_cfg.get("layer_drop_prob", 0.1)
            self.wavlm.config.output_hidden_states = True

        self.out_dim = self.wavlm.config.hidden_size

        peft_cfg = config["model"]["lora"]
        peft_config = LoraConfig(
            r=peft_cfg["r"],
            lora_alpha=peft_cfg["lora_alpha"],
            target_modules=peft_cfg["target_modules"],
            lora_dropout=peft_cfg["lora_dropout"],
            bias=peft_cfg["bias"],
        )
        self.wavlm = get_peft_model(self.wavlm, peft_config)

    def forward(self, input_values, attention_mask=None):
        outputs = self.wavlm(input_values=input_values, attention_mask=attention_mask)

        if self.layer_selection == "last_layer":
            return outputs.last_hidden_state

        if self.layer_selection == "weighted_sum":
            hidden_states = torch.stack(outputs.hidden_states, dim=0)
            if self.training and getattr(self, "layer_drop_prob", 0.0) > 0.0:
                drop_mask = (
                    torch.rand(self.num_layers, device=hidden_states.device)
                    < self.layer_drop_prob
                )
                if drop_mask.all():
                    drop_mask[torch.randint(0, self.num_layers, (1,))] = False
                masked_weights = self.layer_weights.masked_fill(
                    drop_mask, float("-inf")
                )
                weights = F.softmax(masked_weights, dim=-1)
            else:
                weights = F.softmax(self.layer_weights, dim=-1)
            return (hidden_states * weights.view(-1, 1, 1, 1)).sum(dim=0)

        raise ValueError(f"Unsupported layer_selection: {self.layer_selection}")


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, input_dim, attention_dim=128):
        super().__init__()
        self.out_dim = input_dim * 2
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, input_dim),
        )

    def forward(self, x, lengths=None):
        attn_weights = self.attention(x)
        if lengths is not None:
            frame_lengths = (lengths * x.size(1)).long().clamp(min=1)
            mask = (
                torch.arange(x.size(1), device=x.device)[None, :]
                < frame_lengths[:, None]
            )
            attn_weights = attn_weights.masked_fill(~mask.unsqueeze(-1), float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=1)
        mean_pool = torch.sum(x * attn_weights, dim=1)
        std_pool = torch.sqrt(
            torch.sum((x - mean_pool.unsqueeze(1)) ** 2 * attn_weights, dim=1) + 1e-7
        )
        return torch.cat((mean_pool, std_pool), dim=1)


class OCSoftmaxHead(nn.Module):
    def __init__(self, feat_dim, r_real=0.9, r_fake=0.5, alpha=20.0):
        super().__init__()
        self.center = nn.Parameter(torch.randn(1, feat_dim))
        nn.init.kaiming_uniform_(self.center, 0.25)
        self.r_real = r_real
        self.r_fake = r_fake
        self.alpha = alpha
        self.softplus = nn.Softplus()

    def forward(self, x, labels=None):
        center = F.normalize(self.center, p=2, dim=1)
        x = F.normalize(x, p=2, dim=1)
        scores = (x @ center.t()).squeeze(1)

        if labels is None:
            return scores

        bonafide_loss = self.softplus(self.alpha * (self.r_real - scores))
        spoof_loss = self.softplus(self.alpha * (scores - self.r_fake))
        loss = torch.where(labels == 1, bonafide_loss, spoof_loss)
        return loss.mean(), scores


class AudioDeepfakeClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.frontend = WavLMFrontend(config)
        asp_dim = config["model"].get("asp", {}).get("attention_dim", 128)
        self.backend = AttentiveStatisticsPooling(
            input_dim=self.frontend.out_dim, attention_dim=asp_dim
        )

        loss_type = config["training"].get("loss_type", "ocsoftmax")
        if loss_type == "ocsoftmax":
            oc_cfg = config["model"].get("ocsoftmax", {})
            self.head = OCSoftmaxHead(
                feat_dim=self.backend.out_dim,
                r_real=oc_cfg.get("r_real", 0.9),
                r_fake=oc_cfg.get("r_fake", 0.5),
                alpha=oc_cfg.get("alpha", 20.0),
            )
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")

    def forward(self, input_values, attention_mask=None, lengths=None, labels=None):
        features = self.frontend(input_values, attention_mask=attention_mask)
        embeddings = self.backend(features, lengths=lengths)
        return self.head(embeddings, labels=labels)
