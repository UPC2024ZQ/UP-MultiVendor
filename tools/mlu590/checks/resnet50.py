import copy, torch, torch_mlu
from up.models.backbones.mlu590 import bn_relu as fused_i

torch.manual_seed(0)
torch.mlu.set_device(0)


def test(n, c, h):
    m = torch.nn.BatchNorm2d(c).mlu()
    with torch.no_grad():
        m.weight.uniform_(-1, 1)
        m.bias.uniform_(-0.5, 0.5)
    ref = copy.deepcopy(m)
    x = (
        torch.randn(n, c, h, h, device="mlu")
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_()
    )
    xx = x.detach().requires_grad_()
    y = fused_i.apply(m, x)
    yy = ref(xx).relu()
    dy = torch.randn_like(y)
    y.backward(dy)
    yy.backward(dy)
    for key, u, v in [
        ("output", y, yy),
        ("input_grad", x.grad, xx.grad),
        ("weight_grad", m.weight.grad, ref.weight.grad),
        ("bias_grad", m.bias.grad, ref.bias.grad),
        ("mean", m.running_mean, ref.running_mean),
        ("variance", m.running_var, ref.running_var),
        ("batches", m.num_batches_tracked, ref.num_batches_tracked),
    ]:
        torch.testing.assert_close(
            u.cpu(),
            v.cpu(),
            rtol=0.0005,
            atol=0.003 if key in ("weight_grad", "bias_grad") else 0.00005,
        )
    print("verified", n, c, h, flush=True)


for n in (36, 64):
    for c, h in [(64, 56), (128, 56), (128, 28), (256, 28), (256, 14), (512, 14), (512, 7)]:
        test(n, c, h)
print("PASS I", fused_i.calls)
