import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.path import Path

# ===================== 物理参数 =====================
mu = 0.01
k = 0.026
R_gas = 287
gamma = 1.4
cv = R_gas / (gamma - 1.0)

# ===================== 从文件读取 x=-1 远场流场数据 =====================
def load_farfield_data():
    data = np.loadtxt("train_dataset_final.txt", skiprows=1)  # x y p rho vx vy T
    x_data = data[:, 0]
    # 提取 x=-1 截面作为远场条件
    farfield_mask = np.isclose(x_data, -1.0, atol=1e-3)
    farfield_data = data[farfield_mask]

    # 取平均作为远场参考值（也可直接用网络初值）
    p_inf = np.mean(farfield_data[:, 2])
    rho_inf = np.mean(farfield_data[:, 3])
    u_inf = np.mean(farfield_data[:, 4])
    v_inf = np.mean(farfield_data[:, 5])
    T_inf = np.mean(farfield_data[:, 6])

    print("=" * 50)
    print("📌 从 x=-1 截面提取的远场条件：")
    print(f"U_inf = {u_inf:.4f}")
    print(f"V_inf = {v_inf:.4f}")
    print(f"P_inf = {p_inf:.4f}")
    print(f"Rho_inf = {rho_inf:.4f}")
    print(f"T_inf = {T_inf:.4f}")
    print("=" * 50)

    return u_inf, v_inf, p_inf, rho_inf, T_inf


U_inf, V_inf, p_inf, rho_inf, T_inf = load_farfield_data()


# ===================== 远场边界采样（四条边） =====================
def generate_farfield(num=5000):
    xmin, xmax = -1.0, 3.0
    ymin, ymax = -1.5, 1.5
    n = num // 4
    x = np.concatenate([
        np.full(n, xmin), np.full(n, xmax),
        np.linspace(xmin, xmax, n), np.linspace(xmin, xmax, n)
    ])
    y = np.concatenate([
        np.linspace(ymin, ymax, n), np.linspace(ymin, ymax, n),
        np.full(n, ymin), np.full(n, ymax)
    ])
    x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
    y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    x.requires_grad_(True)
    y.requires_grad_(True)
    return x, y


# ===================== 内部流域采样（排除翼型） =====================
def generate_domain(num=30000):
    airfoil = np.loadtxt("crm_nlf.dat", dtype=np.float32)[:, :2]
    path = Path(airfoil)

    xmin, xmax = -1.0, 3.0
    ymin, ymax = -1.5, 1.5

    x_list = []
    y_list = []

    while len(x_list) < num:
        x_cand = np.random.uniform(xmin, xmax, 5000)
        y_cand = np.random.uniform(ymin, ymax, 5000)
        pts = np.column_stack([x_cand, y_cand])
        inside = path.contains_points(pts)

        x_out = x_cand[~inside]
        y_out = y_cand[~inside]

        x_list.extend(x_out)
        y_list.extend(y_out)

    x_final = np.array(x_list[:num])
    y_final = np.array(y_list[:num])

    x = torch.tensor(x_final, dtype=torch.float32).reshape(-1, 1)
    y = torch.tensor(y_final, dtype=torch.float32).reshape(-1, 1)
    x.requires_grad_(True)
    y.requires_grad_(True)
    return x, y


# ===================== 神经网络（带初值化！） =====================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(2, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 5)
        )

        # ===================== 正确做法：初始化最后一层偏置 = 远场值 =====================
        # 让网络一开始就输出远场场量（无偏移、不相加）
        nn.init.constant_(self.fc[-1].weight, 0.0)

        # 偏置分别赋值 p, rho, u, v, T 的远场初值
        self.fc[-1].bias.data[0] = p_inf  # p
        self.fc[-1].bias.data[1] = rho_inf  # rho
        self.fc[-1].bias.data[2] = U_inf  # u
        self.fc[-1].bias.data[3] = V_inf  # v
        self.fc[-1].bias.data[4] = T_inf  # T

    def forward(self, x, y):
        # 🔥 完全干净的推理，不做任何加法，就是网络直接输出
        out = self.fc(torch.cat([x, y], dim=1))
        p     = out[:, 0:1]
        rho   = out[:, 1:2]
        u     = out[:, 2:3]
        v     = out[:, 3:4]
        T     = out[:, 4:5]
        return p, rho, u, v, T


# ===================== 可压缩 NS 方程 =====================
def pde_loss(model, x, y):
    p, rho, u, v, T = model(x, y)

    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
    T_x = torch.autograd.grad(T, x, torch.ones_like(T), create_graph=True)[0]
    T_y = torch.autograd.grad(T, y, torch.ones_like(T), create_graph=True)[0]
    rho_x = torch.autograd.grad(rho, x, torch.ones_like(rho), create_graph=True)[0]
    rho_y = torch.autograd.grad(rho, y, torch.ones_like(rho), create_graph=True)[0]
    p_x = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, torch.ones_like(p), create_graph=True)[0]

    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, torch.ones_like(u_y), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v_x), create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, torch.ones_like(v_y), create_graph=True)[0]
    T_xx = torch.autograd.grad(T_x, x, torch.ones_like(T_x), create_graph=True)[0]
    T_yy = torch.autograd.grad(T_y, y, torch.ones_like(T_y), create_graph=True)[0]

    cont = (rho * u_x + u * rho_x) + (rho * v_y + v * rho_y)
    visc_x = mu * (u_xx + u_yy)
    visc_y = mu * (v_xx + v_yy)
    mom_x = rho * (u * u_x + v * u_y) + p_x - visc_x
    mom_y = rho * (u * v_x + v * v_y) + p_y - visc_y

    E = rho * (cv * T + 0.5 * (u ** 2 + v ** 2))
    E_x = torch.autograd.grad(E, x, torch.ones_like(E), create_graph=True)[0]
    E_y = torch.autograd.grad(E, y, torch.ones_like(E), create_graph=True)[0]
    conv = E_x + E_y
    cond = k * (T_xx + T_yy)
    phi = 2 * (u_x ** 2 + v_y ** 2) + (u_y + v_x) ** 2
    energy = conv - cond - mu * phi

    state = p - rho * R_gas * T

    return (
            torch.mean(cont ** 2) +
            torch.mean(mom_x ** 2) +
            torch.mean(mom_y ** 2) +
            torch.mean(energy ** 2) +
            torch.mean(state ** 2)
    )


# ===================== 远场边界条件 =====================
def bc_loss(model, x, y):
    p, rho, u, v, T = model(x, y)
    return (
            torch.mean((u - U_inf) ** 2) +
            torch.mean((v - V_inf) ** 2) +
            torch.mean((p - p_inf) ** 2) +
            torch.mean((rho - rho_inf) ** 2) +
            torch.mean((T - T_inf) ** 2)
    )


# ===================== 训练 =====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    x_dom, y_dom = generate_domain(10000)
    x_bc, y_bc = generate_farfield(4000)

    x_dom, y_dom = x_dom.to(device), y_dom.to(device)
    x_bc, y_bc = x_bc.to(device), y_bc.to(device)

    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=8e-4)

    for epoch in range(3000):
        model.train()
        loss_pde = pde_loss(model, x_dom, y_dom)
        loss_bc = bc_loss(model, x_bc, y_bc)
        loss = 0.1 * loss_pde + loss_bc

        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch % 300 == 0:
            print(f"epoch {epoch:4d} | pde:{loss_pde.item():.2e} | bc:{loss_bc.item():.2e}")

    return model, device


# ===================== 绘图 =====================
if __name__ == "__main__":
    model, device = main()

    model.eval()
    with torch.no_grad():
        xg = torch.linspace(-1, 3, 300, device=device)
        yg = torch.linspace(-1.5, 1.5, 150, device=device)
        X, Y = torch.meshgrid(xg, yg, indexing='ij')
        p, rho, u, v, T = model(X.reshape(-1, 1), Y.reshape(-1, 1))

    af = np.loadtxt("crm_nlf.dat")[:, :2]
    X = X.cpu().T
    Y = Y.cpu().T
    P = p.reshape(300, 150).cpu().T
    R = rho.reshape(300, 150).cpu().T
    U = u.reshape(300, 150).cpu().T
    V = v.reshape(300, 150).cpu().T
    vel = torch.sqrt(U ** 2 + V ** 2)

    plt.figure(figsize=(16, 10))
    plt.subplot(221);
    plt.contourf(X, Y, P, 100, cmap='jet');
    plt.plot(af[:, 0], af[:, 1], 'w', lw=1.5);
    plt.title('Pressure');
    plt.axis('equal');
    plt.colorbar()
    plt.subplot(222);
    plt.contourf(X, Y, R, 100, cmap='jet');
    plt.plot(af[:, 0], af[:, 1], 'w', lw=1.5);
    plt.title('Density');
    plt.axis('equal');
    plt.colorbar()
    plt.subplot(223);
    plt.contourf(X, Y, U, 100, cmap='jet');
    plt.plot(af[:, 0], af[:, 1], 'w', lw=1.5);
    plt.title('U');
    plt.axis('equal');
    plt.colorbar()
    plt.subplot(224);
    plt.contourf(X, Y, vel, 100, cmap='jet');
    plt.plot(af[:, 0], af[:, 1], 'w', lw=1.5);
    plt.title('Velocity');
    plt.axis('equal');
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('pure_physics_result.png', dpi=300)
    plt.show()