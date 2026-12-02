"""CPU rerun of #30's 16K passkey test for a NoPE Llama arm (ERRATA E642-E653).

    python3 -I errata/d30_passkey_cpu.py SEED "ARM" OUT.json      # from the repository root

Executes research/tricennial_unified_50m_gpu.py's UnifiedLM, gen_passkey_batch and run_module2_passkey_64x
unchanged except: triton is stubbed (names only in the exec globals) (only the so16 mixer needs it, not used by the arms rerun here), the
device is the CPU, fp32 instead of bf16 autocast, the seed 42 is replaced by SEED, and only ARM is run.
ARM is one of: llama_rope, llama_nope, llama_nope_ssmax (SwiGLU MLP, 4 attention layers, 100% KV).
"""
import sys, json, types, contextlib
seed = int(sys.argv[1]); arm = sys.argv[2]
tr = types.ModuleType('triton'); tr.jit = lambda f: f
tl = types.ModuleType('triton.language'); tl.constexpr = int
tr.language = tl
src = open('research/tricennial_unified_50m_gpu.py').read().split('def main():')[0]
src = src.replace('import triton\nimport triton.language as tl', '')
src = src.replace('assert torch.cuda.is_available(), "CUDA GPU required!"', '')
src = src.replace('DEV = torch.device("cuda")', 'DEV = torch.device("cpu"); torch.set_num_threads(3)')
src = src.replace('GPU_NAME = torch.cuda.get_device_name(0)', 'GPU_NAME = "CPU"')
src = src.replace('torch.amp.autocast("cuda", dtype=torch.bfloat16)', 'contextlib.nullcontext()')
src = src.replace('torch.manual_seed(42)\n        rng = np.random.default_rng(42)', 'torch.manual_seed(SEED)\n        rng = np.random.default_rng(SEED)')
cfg = {'llama_rope': '("Llama-3 (RoPE + SwiGLU, 100% KV)", ["rope_attn"] * 4, "swiglu")',
       'llama_nope': '("Llama-3 NoPE", ["nope"] * 4, "swiglu")',
       'llama_nope_ssmax': '("Llama-3 NoPE-SSMax", ["nope_ssmax"] * 4, "swiglu")'}[arm]
a = src.index('    configs = [\n        ("Llama-3 (RoPE'); b = src.index('    ]\n', a) + 6
src = src[:a] + '    configs = [' + cfg + ']\n' + src[b:]
g = {'triton': tr, 'tl': tl, 'SEED': seed, 'contextlib': contextlib, '__name__': 'x'}
exec(src, g)
r = g['run_module2_passkey_64x']()
json.dump({'seed': seed, 'arm': arm, 'result': r}, open(sys.argv[3], 'w'), indent=1)
