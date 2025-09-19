# Aneurysm Blood Flow Dynamics using Physics-Informed Neural Networks (PINNs)
**Author:** Souvik Roy  

This repository implements a Physics-Informed Neural Network (PINN) to model blood flow dynamics in an aneurysm.  
Instead of relying purely on data, the PINN embeds **governing physical laws** (Navier–Stokes and continuity equations) into the loss function, enabling physics-constrained learning.

---

## 📖 Theoretical Background

### 1. Governing Equations
Blood flow is governed by the **incompressible Navier–Stokes equations** and the **continuity equation**:

**Momentum (Navier–Stokes):**

$\rho \left( \frac{\partial \mathbf{u}}{\partial t} + \mathbf{u} \cdot \nabla \mathbf{u} \right) 
= -\nabla p + \mu \nabla^2 \mathbf{u}$

**Continuity (incompressibility):**

$\nabla \cdot \mathbf{u} = 0$

Where:
- $u = (u, v, w)$ → velocity vector  
- $p$ → pressure  
- $\rho$ → density of blood  
- $\mu$ → dynamic viscosity  

---

### 2. Non-Dimensionalization
To stabilize training and improve generalization, we work with **dimensionless forms** of the PDEs.  
Let:

$x^* = \frac{x}{L}, \quad t^* = \frac{tU}{L}, \quad \mathbf{u}^* = \frac{\mathbf{u}}{U}, \quad p^* = \frac{p}{\rho U^2}$

Substituting yields:

**Dimensionless Navier–Stokes:**

$\frac{$\partial u^{*}}{\partial t^{*}} + u^{*}\cdot \nabla^{*}u^{*} = -\nabla^{*}p^{*} + \frac{1}{Re}\nabla^{*2}u^{*}
\nabla^{*}\cdot u^{*} = 0$


**Dimensionless Continuity:**

$\nabla^* \cdot \mathbf{u}^* = 0$

where the **Reynolds number** is:

$Re = \frac{\rho U L}{\mu}$


---

### 3. Physics-Informed Loss Function
The PINN minimizes a composite loss:


$L_{Total}$ = $\beta L_{data}$ + $\alpha (L_{NS} + L_{cont})$ 

- **Data Loss $L_{data}$**: Ensures predictions match available velocity/pressure data.  
- **Navier–Stokes Residual $L_{NS}$**: Penalizes violations of the dimensionless momentum equation.  
- **Continuity Residual $L_{cont}$**: Enforces incompressibility.  

This allows the network to learn physically consistent flow fields even with limited data.

---

## 📂 Project Structure
- **pinn_basic.ipynb** → Main Jupyter Notebook with implementation, training, and results.  

---

## ⚙️ Requirements
- Python 3.x  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  
- Pandas  
- Meshio  

Install dependencies with:
```bash
pip install -r requirements.txt
