"""Explicit, opt-in parameter selection for controlled fine-tuning."""
def select_trainable_parameters(model, prefixes=None):
    if prefixes is None:
        return None
    if not isinstance(prefixes, list) or not prefixes or any(not isinstance(p, str) or not p for p in prefixes):
        raise ValueError('trainable_parameter_prefixes must be a nonempty list of strings')
    names = dict(model.named_parameters())
    for prefix in prefixes:
        if not any(name == prefix or name.startswith(prefix + '.') for name in names):
            raise ValueError(f'No parameters match {prefix!r}')
    selected = []
    for name, parameter in names.items():
        enabled = any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes)
        parameter.requires_grad_(enabled)
        if enabled:
            selected.append(name)
    return dict(names=selected, trainable=sum(p.numel() for p in names.values() if p.requires_grad),
                total=sum(p.numel() for p in names.values()))
