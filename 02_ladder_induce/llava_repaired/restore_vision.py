import json

def restore_vision(runner, checkpoint, torch):
    from safetensors import safe_open
    weight_map = json.loads((checkpoint / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
    prefix = 'model.vision_tower.vision_tower.'
    keys = {k[len(prefix):]: v for (k, v) in weight_map.items() if k.startswith(prefix + 'vision_model.')}
    target = runner.model.get_vision_tower().vision_tower.state_dict()
    assert len(keys) == 421 and set(keys) == set(target), 'Unexpected checkpoint/vision state layout'
    selected = {'vision_model.embeddings.patch_embedding.weight', 'vision_model.encoder.layers.0.self_attn.q_proj.weight', 'vision_model.encoder.layers.25.mlp.fc2.weight'}
    checks = {}
    copied = 0
    with torch.no_grad():
        for shard in sorted(set(keys.values())):
            with safe_open(str(checkpoint / shard), framework='pt', device='cpu') as f:
                for name in sorted((k for (k, v) in keys.items() if v == shard)):
                    weight = f.get_tensor(prefix + name)
                    dest = target[name]
                    assert tuple(weight.shape) == tuple(dest.shape)
                    dest.copy_(weight.to(device=dest.device, dtype=dest.dtype))
                    copied += 1
                    if name in selected:
                        checks[name] = bool(torch.equal(dest.detach().cpu(), weight.to(dest.dtype)))
    assert copied == 421 and set(checks) == selected and all(checks.values())
    return {'restored_tensors': copied, 'sample_checks': checks, 'model_files_modified': False}
