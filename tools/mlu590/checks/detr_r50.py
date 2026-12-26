import torch, torch_mlu
from up.tasks.det.plugins.detr.models import mlu_matching as new
from up.tasks.det.plugins.detr.official.detr import SetCriterion
from up.tasks.det.plugins.detr.official.matcher import HungarianMatcher
import os
from up.tasks.det.plugins.detr.official import detr_g as g
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d
from torchvision.models.resnet import Bottleneck

torch.mlu.set_device(0)
torch.manual_seed(42)
for fmt in (torch.contiguous_format, torch.channels_last):
    for c in (64, 256, 2048):
        shape = (2, c, 13, 17)
        bn = FrozenBatchNorm2d(c).to("mlu:0")
        bn.weight.normal_()
        bn.bias.normal_()
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.3, 2)

        def data():
            return torch.randn(shape, device="mlu:0").contiguous(memory_format=fmt).requires_grad_()

        x, r = data(), data()
        for skip in (None, r):
            ref = torch.relu(bn(x) if skip is None else bn(x) + r)
            y = g.affine(x, bn, skip)
            args = [x] if skip is None else [x, r]
            dy = torch.randn_like(y)
            torch.testing.assert_close(y, ref, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(
                torch.autograd.grad(y, args, dy),
                torch.autograd.grad(ref, args, dy),
                atol=2e-6,
                rtol=1e-5,
            )
        print("PASS affine", fmt, c)
m = Bottleneck(256, 64, norm_layer=FrozenBatchNorm2d).to("mlu:0")
x = torch.randn(2, 256, 23, 31, device="mlu:0", requires_grad=True)
y = m(x)
z = g.bottleneck(m, x)
dy = torch.randn_like(y)
torch.testing.assert_close(y, z)
torch.testing.assert_close(
    torch.autograd.grad(y, [x, *m.parameters()], dy),
    torch.autograd.grad(z, [x, *m.parameters()], dy),
    rtol=1e-4,
    atol=1e-4,
)
print("PASS Bottleneck")


def reference(r, x, drop):
    u = torch.rand_like(x)
    return r + (x * (u > drop.p)) * (1 / (1 - drop.p))


x = torch.randn(100, 8, 256, device="mlu:0", requires_grad=True)
r = torch.randn_like(x, requires_grad=True)
drop = torch.nn.Dropout(0.1)
torch.mlu.manual_seed_all(231)
y = reference(r, x, drop)
torch.mlu.manual_seed_all(231)
z = g.dropadd(r, x, drop)
dy = torch.randn_like(y)
torch.testing.assert_close(y, z)
torch.testing.assert_close(torch.autograd.grad(y, [x, r], dy), torch.autograd.grad(z, [x, r], dy))
print("PASS Dropout Add")


c = SetCriterion(91, HungarianMatcher(1, 5, 2), {}, 0.1, ["labels", "boxes", "cardinality"]).to(
    "mlu:0"
)
for sizes in [[0, 1, 2, 3, 4, 6, 12, 23], [7] * 8, [0] * 8]:
    t = [
        dict(boxes=torch.rand(n, 4).to("mlu:0"), labels=torch.randint(1, 91, (n,)).to("mlu:0"))
        for n in sizes
    ]
    l = [
        dict(
            pred_logits=torch.randn(8, 100, 92).to("mlu:0"),
            pred_boxes=torch.rand(8, 100, 4).to("mlu:0"),
        )
        for _ in range(6)
    ]
    out = dict(**l[0], aux_outputs=l[1:])
    os.environ["UP_MLU590_DETR"] = "off"
    baseline_indices = new.match_layers(c.matcher, l, t)
    baseline_losses = new.decoder_losses(c, out, t)
    os.environ["UP_MLU590_DETR"] = "J"
    torch.testing.assert_close(baseline_indices, new.match_layers(c.matcher, l, t), rtol=0, atol=0)
    torch.testing.assert_close(baseline_losses, new.decoder_losses(c, out, t))
    print("PASS", sizes)

from up.tasks.det.plugins.detr.official import detr_j

torch.backends.mlu.matmul.allow_tf32 = False
torch.backends.cnnl.allow_tf32 = True
for width in [1, 88, 208, 950, 1050, 2051]:
    for density in [0.0, 0.35, 1.0]:
        mask = (torch.rand(8, width * 2, device="mlu:0") < density)[:, ::2]
        expected = (
            torch.zeros_like(mask, dtype=torch.float32)
            .masked_fill_(mask, float("-inf"))
            .repeat_interleave(8, 0)
            .unsqueeze(1)
        )
        torch.testing.assert_close(detr_j.pad_rows(mask, 8), expected, atol=0, rtol=0)
print("PASS J mask")
from up.tasks.det.plugins.detr.official.transformer import Transformer

kwargs = dict(
    d_model=256, nhead=8, num_encoder_layers=6, num_decoder_layers=6, return_intermediate_dec=True
)
base = Transformer(**kwargs).train().to("mlu:0")
trial = Transformer(**kwargs).train().to("mlu:0")
trial.load_state_dict(base.state_dict())
for h, w in [(8, 11), (13, 16), (25, 38)]:
    src = torch.randn(8, 256, h, w, device="mlu:0").requires_grad_()
    pos = torch.randn(8, h, w, 256, device="mlu:0").permute(0, 3, 1, 2)
    mask = torch.zeros(8, h, w, dtype=torch.bool, device="mlu:0")
    mask[:4, :, -1] = True
    query = torch.randn(100, 256, device="mlu:0", requires_grad=True)
    scale = torch.randn(6, 8, 100, 256, device="mlu:0")

    def test(net):
        torch.mlu.manual_seed_all(123)
        hs, mem = net(src, mask, query, pos)
        grads = torch.autograd.grad((hs * scale).mean(), [src, query, *net.parameters()])
        return hs.detach(), mem.detach(), grads

    os.environ["UP_MLU590_DETR"] = "G"
    ref = test(base)
    os.environ["UP_MLU590_DETR"] = "J"
    count = detr_j.calls
    got = test(trial)
    assert detr_j.calls - count == 12
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    assert got[0].is_contiguous()
    print("PASS layout forward/backward", h, w, len(got[2]))

print("PASS J checks")
