"""Verified repaired loader extracted from the successful diagnostic prefix."""
import ast,collections,hashlib,importlib.util,json,os,sys,time,traceback
from pathlib import Path
CODE=Path(__file__).resolve().parent
EXPECTED_CORE="63dfbe664e6f37eeb2cf5eef1918b637a8e39a459198593e5eee44a62b6e3588"
def load_verified(checkpoint,upstream,output):
 CKPT=Path(checkpoint);R=Path(output)
 assert hashlib.sha256((CODE/'runner_core.py').read_bytes()).hexdigest()==EXPECTED_CORE
 sys.path.insert(0,str(Path(upstream).resolve()))
 def put(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 import torch, numpy as np
 from safetensors import safe_open
 torch.cuda.set_device(0)
 torch.manual_seed(20261029)
 torch.set_num_threads(2)
 spec = importlib.util.spec_from_file_location('original_runner', CODE / 'runner_core.py')
 mod = importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 runner = mod.make_runner('LLaVA-Video-7B', 'cuda:0', {'LLaVA-Video-7B': str(CKPT)}, llava_frames=64)
 runner.load()
 from restore_vision import restore_vision
 restore = restore_vision(runner, CKPT, torch)
 model = runner.model
 vision = model.get_vision_tower()
 layers = model.get_model().layers
 original_cfg = json.loads((CKPT / 'config.json').read_text())
 loaded_cfg = model.config.to_dict()
 put('loaded_config.json', {'checkpoint': original_cfg, 'loaded': loaded_cfg, 'restore': restore, 'torch': torch.__version__})
 state = model.state_dict()
 wm = json.loads((CKPT / 'model.safetensors.index.json').read_text())['weight_map']
 mismatch = []
 missing = []
 vocab_resize = []
 checked = collections.Counter()
 finite = True
 for shard in sorted(set(wm.values())):
     with safe_open(str(CKPT / shard), framework='pt', device='cpu') as f:
         for key in [k for (k, v) in wm.items() if v == shard]:
             if key not in state:
                 missing.append(key)
                 continue
             actual = state[key].detach().cpu()
             expected = f.get_tensor(key).to(actual.dtype)
             group = 'vision' if '.vision_tower.' in key else 'projector' if '.mm_projector.' in key else 'other'
             checked[group] += 1
             if actual.shape != expected.shape and key in ('model.embed_tokens.weight', 'lm_head.weight'):
                 overlap = min(actual.shape[0], expected.shape[0])
                 same = torch.equal(actual[:overlap], expected[:overlap])
                 vocab_resize.append({'key': key, 'loaded_shape': list(actual.shape), 'checkpoint_shape': list(expected.shape), 'overlap_rows': overlap, 'overlap_bitwise_equal': same, 'tokenizer_length': len(runner.tokenizer)})
                 if not same or actual.shape[0] != len(runner.tokenizer) or actual.shape[0] > expected.shape[0]:
                     mismatch.append(key)
             elif not torch.equal(actual, expected):
                 mismatch.append(key)
             finite = finite and bool(torch.isfinite(actual).all())
             del actual, expected
 put('weights_audit.json', {'checked': dict(checked), 'mismatch': mismatch, 'missing': missing, 'all_finite': finite, 'vocab_resize': vocab_resize, 'checkpoint_files_modified': False})
 assert not mismatch and (not missing) and finite, 'Weight mismatch; stop before drawing input conclusions'
 del state
 torch.cuda.empty_cache()
 def only_last_position(module, args):
     x = args[0]
     return (x[:, -1:, :],) + args[1:]
 with torch.inference_mode():
     x = torch.randn(1, 4, model.config.hidden_size, device='cuda:0', dtype=model.lm_head.weight.dtype)
     full = model.lm_head(x)[:, -1:, :]
     last = model.lm_head(x[:, -1:, :])
     torch.testing.assert_close(full, last, rtol=0.02, atol=0.02)
     check = {'passed': True, 'max_abs_diff': float((full - last).abs().max()), 'used_logits': 'last sequence position only, same as greedy generation; no loss/teacher forcing', 'runtime': 'official pinned4.40.0.dev0'}
     del x, full, last
 put('last_logit_equivalence.json', check)
 model.lm_head.register_forward_pre_hook(only_last_position)
 return runner,mod,torch
