import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path as mplPath
from scipy.interpolate import griddata

# ===================== 1. 加载数据 =====================
# 原始数据
orig_data = np.loadtxt("train_dataset_final.txt", skiprows=1)
x_orig = orig_data[:, 0]
y_orig = orig_data[:, 1]
p_orig = orig_data[:, 2]
rho_orig = orig_data[:, 3]
u_orig = orig_data[:, 4]
v_orig = orig_data[:, 5]
T_orig = orig_data[:, 6]

# 预测数据（你训练后保存的结果）
pred_data = np.loadtxt("predicted_result.txt", skiprows=1)
x_pred = pred_data[:, 0]
y_pred = pred_data[:, 1]
p_pred = pred_data[:, 2]
rho_pred = pred_data[:, 3]
u_pred = pred_data[:, 4]
v_pred = pred_data[:, 5]
T_pred = pred_data[:, 6]

# ===================== 2. 计算误差 =====================
def rel_err(pred, true):
    return np.abs(pred - true) / (np.abs(true) + 1e-9) * 100  # %

err_p = rel_err(p_pred, p_orig)
err_rho = rel_err(rho_pred, rho_orig)
err_u = rel_err(u_pred, u_orig)
err_v = rel_err(v_pred, v_orig)
err_T = rel_err(T_pred, T_orig)

# 统计
print("="*60)
print("        原始数据 VS PINN预测结果 误差对比")
print("="*60)
print(f"压力 p    | 平均误差: {err_p.mean():.2f}%   | 最大误差: {err_p.max():.2f}%")
print(f"密度 rho  | 平均误差: {err_rho.mean():.2f}% | 最大误差: {err_rho.max():.2f}%")
print(f"速度 u    | 平均误差: {err_u.mean():.2f}%   | 最大误差: {err_u.max():.2f}%")
print(f"速度 v    | 平均误差: {err_v.mean():.2f}%   | 最大误差: {err_v.max():.2f}%")
print(f"温度 T    | 平均误差: {err_T.mean():.2f}%   | 最大误差: {err_T.max():.2f}%")
print("="*60)
print(f"✅ 超过 10% 误差点数：")
print(f"p: {(err_p>10).sum()} 个")
print(f"rho: {(err_rho>10).sum()} 个")
print(f"u: {(err_u>10).sum()} 个")
print(f"v: {(err_v>10).sum()} 个")
print(f"T: {(err_T>10).sum()} 个")
print("="*60)

# ===================== 3. 绘图对比 =====================
def mask_airfoil(xi, yi):
    af = np.loadtxt("crm_nlf.dat")[:, :2]
    path = mplPath(af)
    pts = np.stack([xi.flatten(), yi.flatten()], axis=1)
    return path.contains_points(pts).reshape(xi.shape)

# 网格
xi = np.linspace(-1, 3, 300)
yi = np.linspace(-1.5, 1.5, 150)
X, Y = np.meshgrid(xi, yi)
inside = mask_airfoil(X, Y)

# -------------------- 画 预测场 + 误差场（完整） --------------------
fig, axes = plt.subplots(2, 5, figsize=(25, 10))  # 2行5列：全部物理量

names = ['Pressure p', 'Density rho', 'Velocity u', 'Velocity v', 'Temperature T']
fields = [p_pred, rho_pred, u_pred, v_pred, T_pred]
errs = [err_p, err_rho, err_u, err_v, err_T]

# 第一行：预测场
for i in range(5):
    f = griddata((x_orig, y_orig), fields[i], (X, Y), method='linear')
    f[inside] = np.nan
    im = axes[0, i].contourf(X, Y, f, 150, cmap='jet')
    axes[0, i].plot(np.loadtxt("crm_nlf.dat")[:,0], np.loadtxt("crm_nlf.dat")[:,1], 'w', lw=2)
    axes[0, i].set_title(f'Predicted {names[i]}', fontsize=12)
    axes[0, i].axis('equal')
    plt.colorbar(im, ax=axes[0, i])

# 第二行：相对误差云图（全部都画！）
for i in range(5):
    e = griddata((x_orig, y_orig), errs[i], (X, Y), method='linear')
    e[inside] = np.nan
    im = axes[1, i].contourf(X, Y, e, levels=np.linspace(0, 15, 30), cmap='jet')
    axes[1, i].plot(np.loadtxt("crm_nlf.dat")[:,0], np.loadtxt("crm_nlf.dat")[:,1], 'w', lw=2)
    axes[1, i].set_title(f'Relative Error {names[i]} (%)', fontsize=12)
    axes[1, i].axis('equal')
    plt.colorbar(im, ax=axes[1, i])

plt.suptitle('PINN Prediction & Relative Error Cloud Maps', fontsize=16)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,10))

# ---------------- 压力 p ----------------
plt.subplot(2,2,1)
plt.scatter(p_orig, p_pred, s=3, alpha=0.5)
plt.plot([p_orig.min(),p_orig.max()],[p_orig.min(),p_orig.max()],'r--',lw=2)
# 10% 误差线
plt.plot(p_orig, p_orig*1.1, 'g--', lw=1.5, label='+10%')
plt.plot(p_orig, p_orig*0.9, 'g--', lw=1.5, label='-10%')
plt.xlabel('Original p')
plt.ylabel('Predicted p')
plt.title('Pressure')
plt.axis('equal')
plt.legend()

# ---------------- 速度 u ----------------
plt.subplot(2,2,2)
plt.scatter(u_orig, u_pred, s=3, alpha=0.5)
plt.plot([u_orig.min(),u_orig.max()],[u_orig.min(),u_orig.max()],'r--',lw=2)
plt.plot(u_orig, u_orig*1.1, 'g--', lw=1.5)
plt.plot(u_orig, u_orig*0.9, 'g--', lw=1.5)
plt.xlabel('Original u')
plt.ylabel('Predicted u')
plt.title('Velocity U')
plt.axis('equal')

# ---------------- 密度 rho ----------------
plt.subplot(2,2,3)
plt.scatter(rho_orig, rho_pred, s=3, alpha=0.5)
plt.plot([rho_orig.min(),rho_orig.max()],[rho_orig.min(),rho_orig.max()],'r--',lw=2)
plt.plot(rho_orig, rho_orig*1.1, 'g--', lw=1.5)
plt.plot(rho_orig, rho_orig*0.9, 'g--', lw=1.5)
plt.xlabel('Original rho')
plt.ylabel('Predicted rho')
plt.title('Density')
plt.axis('equal')

# ---------------- 温度 T ----------------
plt.subplot(2,2,4)
plt.scatter(T_orig, T_pred, s=3, alpha=0.5)
plt.plot([T_orig.min(),T_orig.max()],[T_orig.min(),T_orig.max()],'r--',lw=2)
plt.plot(T_orig, T_orig*1.1, 'g--', lw=1.5)
plt.plot(T_orig, T_orig*0.9, 'g--', lw=1.5)
plt.xlabel('Original T')
plt.ylabel('Predicted T')
plt.title('Temperature')
plt.axis('equal')

plt.suptitle('True Value vs Prediction Scatter Plot', fontsize=14)
plt.tight_layout()
plt.show()