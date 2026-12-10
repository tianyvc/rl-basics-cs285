import torch
import torch.nn as nn
import torch.distributions as dist

def part1_linear_fit():
    print("===== Part1: fit y=2x+1, hand grad vs autograd =====")
    # 固定数据
    x = torch.linspace(0, 1, 10, dtype=torch.float32)
    y_true = 2 * x + 1

    # 参数 w, b，需要求导
    w = torch.tensor([0.0], requires_grad=True)
    b = torch.tensor([0.0], requires_grad=True)
    lr = 0.1
    iters = 800

    for i in range(iters):
        y_pred = w * x + b
        loss = torch.mean((y_pred - y_true) ** 2)

        # autograd 版本
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

        if i % 100 == 0:
            print(f"iter {i:4d} | w={w.item():.3f}, b={b.item():.3f}, loss={loss.item():.4f}")

    # 手写梯度验算（公式：MSE = E[(wx+b-y)^2]）
    # dL/dw = 2 * mean( (wx+b-y)*x )
    # dL/db = 2 * mean( wx+b-y )
    with torch.no_grad():
        yp = w * x + b
        dw_hand = 2 * torch.mean((yp - y_true) * x)
        db_hand = 2 * torch.mean(yp - y_true)
    print(f"\nFinal: w={w.item():.3f}, b={b.item():.3f}")
    print(f"Hand calc grad dw={dw_hand.item():.3f}, db={db_hand.item():.3f}")
    print("(loss 趋近 0，w→2，b→1 为正确)\n")


def part2_dist_logprob_shape():
    print("===== Part2: Categorical & Normal log_prob shape =====")
    batch_size = 32
    num_action = 2
    action_dim = 4

    # logits: [batch, num_classes] = [32, 2]
    logits = torch.randn(batch_size, num_action)
    cat = dist.Categorical(logits=logits)
    act_cat = cat.sample()  # [32]
    logp_cat = cat.log_prob(act_cat)
    print(f"Categorical: logits {logits.shape}, act {act_cat.shape}, log_prob {logp_cat.shape}")
    # 要求 logp_cat.shape == [32]

    # 多维正态：每个动作 4 维
    mu = torch.randn(batch_size, action_dim)
    std = torch.ones_like(mu) * 0.5
    norm = dist.Normal(mu, std)
    act_norm = norm.sample()  # [32, 4]
    logp_norm_each = norm.log_prob(act_norm)  # [32, 4] 每一维单独 log prob
    logp_norm_sum = logp_norm_each.sum(dim=-1)  # 动作联合概率求和 -> [32]
    print(f"Normal: act {act_norm.shape}, per-dim logp {logp_norm_each.shape}, summed logp {logp_norm_sum.shape}")
    print()


def part3_grad_and_nograd():
    print("===== Part3: backward 产生梯度，no_grad 不累积 =====")
    param = nn.Parameter(torch.tensor([1.0]))
    loss = (param ** 2)
    loss.backward()
    print(f"after backward, param.grad = {param.grad.item()}")

    # no_grad 块内计算，不会记录计算图、不会产生梯度
    with torch.no_grad():
        loss2 = (param ** 3)
        # loss2.backward()  # 放开会报错！无计算图
    print("torch.no_grad() 内不会构建计算图，采样评估不会累积梯度\n")


def part4_broadcast_trap():
    print("===== Part4: broadcast shape trap [32] - [32,1] =====")
    a = torch.randn(32)
    b = torch.randn(32, 1)
    c = a - b
    print(f"a shape {a.shape}, b shape {b.shape}, result c shape {c.shape}")
    print("⚠️ 广播得到 [32,32]，不是想要的 [32]！")

    # shape 断言示例，写在 loss 入口防止这种 bug
    def safe_loss(loss_tensor):
        assert loss_tensor.dim() == 1 and loss_tensor.shape[0] == 32, \
            f"loss shape wrong! got {loss_tensor.shape}"
        return loss_tensor
    # safe_loss(c)  # 打开会触发断言报错
    print()


def part5_target_network():
    print("===== Part5: online vs target network =====")
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor([0.0]))
        def forward(self, x):
            return self.w * x

    online = Net()
    target = Net()
    # 复制参数到 target
    target.load_state_dict(online.state_dict())
    print(f"Before update: online.w={online.w.item()}, target.w={target.w.item()}")

    # 更新 online
    opt = torch.optim.SGD(online.parameters(), lr=0.5)
    x = torch.tensor([1.0])
    loss = (online(x) - torch.tensor([5.0])) ** 2
    loss.backward()
    opt.step()
    opt.zero_grad()
    print(f"After online update: online.w={online.w.item()}, target.w={target.w.item()}")

    # 显式同步 target
    target.load_state_dict(online.state_dict())
    print(f"After sync target: online.w={online.w.item()}, target.w={target.w.item()}")
    print()


if __name__ == "__main__":
    part1_linear_fit()
    part2_dist_logprob_shape()
    part3_grad_and_nograd()
    part4_broadcast_trap()
    part5_target_network()
