"""Compare the active TAL and BN-SiLU kernels with PyTorch on an MLU."""
import copy
import torch
import torch_mlu
from up.tasks.det.plugins.yolo26.models import tal_fused, bn_silu

torch.manual_seed(42)
torch.mlu.set_device(0)
anchors = torch.rand(8400, 2, device="mlu")
boxes = torch.tensor([[[0.25, 0.3, 0.9, 0.6], [0.0, 0.0, 1.0, 1.0]]], device="mlu")
valid = torch.tensor([[[1.0], [0.0]]], device="mlu")
mask = tal_fused.candidates(anchors, boxes, valid, 1e-9)
delta = torch.cat((anchors - boxes[..., None, :2], boxes[..., None, 2:] - anchors), dim=-1)
expected = (delta.amin(-1) > 1e-9).float() * valid
torch.testing.assert_close(mask, expected)
scores = torch.rand_like(mask)
for k in (1, 10):
    selected = torch.zeros_like(mask).scatter_(-1, scores.topk(k).indices, 1)
    torch.testing.assert_close(tal_fused.select(scores, mask, k), selected * expected)
print("PASS TAL")
bn = torch.nn.BatchNorm2d(128).mlu()
ref = copy.deepcopy(bn)
x = (
    torch.randn(32, 128, 80, 80, device="mlu", dtype=torch.float16)
    .contiguous(memory_format=torch.channels_last)
    .requires_grad_()
)
z = x.detach().requires_grad_()
y = bn_silu.Fused.apply(x, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps, bn.momentum)
baseline = torch.nn.functional.silu(ref(z))
dy = torch.randn_like(y)
y.backward(dy)
baseline.backward(dy)
for out, target in [
    (y, baseline),
    (x.grad, z.grad),
    (bn.running_mean, ref.running_mean),
    (bn.running_var, ref.running_var),
]:
    torch.testing.assert_close(out, target, rtol=0.005, atol=0.005)
for actual, expected in [(bn.weight.grad, ref.weight.grad), (bn.bias.grad, ref.bias.grad)]:
    relative = ((actual - expected).norm() / expected.norm()).item()
    print("parameter gradient relative L2", relative)
    assert relative < 0.005
print("PASS BN SiLU")
