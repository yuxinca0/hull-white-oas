# Project Understanding

## 1. Callable Bond

```
OAS
├─ ← 市场全价 100.1583       [OAS 的定义：模型价(s) = 市场价]
├─ ← 求根器 Brent            [每次求值是一次 PDE；有括号区间、保证收敛、不需要导数]
└─ ← 模型价 P(s)
    ├─ ← 债券条款（票息、赎回日程、赎回价）  [决定现金流和行权规则：通知日取 V = min(V, 赎回支付额的现值)]
    ├─ ← 数值方法 PDE（树、MC+LSM 交叉验证）  [百慕大式赎回，没有闭式解]
    └─ ← HW 模型：a, σ, θ(t)
        ├─ θ(t) ← 初始远期曲线 f(0,t)   [θ 让模型精确复现今天的曲线]
        ├─ σ ← co-terminal swaption 波动率（VCUB，SOFR）  [σ 要反映这只债内含期权的市场价格]
        │    ← Jamshidian 闭式解 ← 同一条曲线的远期互换利率和年金
        └─ a ← 固定值 + 敏感性分析   [只有一组 co-terminal 报价，同时校 a 和 σ 不稳定]

曲线 ← 必须是 SOFR：
   ① swaption 在 SOFR 曲线上报价和贴现，σ 和曲线要来自同一个市场
   ② Bloomberg 的 OAS 以 S490 为基准，要和外部结果对照就得用同一条曲线
```

1. Z-spread

$$
\begin{aligned}
\text{Z-spread} &= \text{OAS} + \text{Option Cost} \\
\text{Mid 99.3805:}\quad 69.3\ \text{bp} &= 23.7\ \text{bp} + 45.6\ \text{bp}
\end{aligned}
$$

2. Mid price <small>(Data source: BVAL)</small>

$$
\begin{aligned}
\text{Mid} &= \frac{\text{Bid} + \text{Ask}}{2} \\
99.3805 &= \frac{99.273 + 99.488}{2}
\end{aligned}
$$

3. Z-spread：从 SOFR 零息曲线到 Z-spread

$$
\begin{aligned}
\text{Dirty} &= \text{Clean} + \text{Accrued} = 99.3805 + 0.7778 = 100.1583 \\
\text{Accrued} &= \text{Coupon} \times \frac{\text{Days}}{360} = 5 \times \frac{56}{360} = 0.7778 \\
\sum_{i=1}^{6} CF_i\, e^{-\left(R(0,t_i) + z\right) t_i} &= 100.1583 \quad\Rightarrow\quad z = 69.3\ \text{bp}
\end{aligned}
$$

<p align="center"><img src="images/zspread_cashflows.png" alt="Z-spread 现金流贴现" width="680"></p>

   - $R(0,t_i)$：bootstrap 得到的 SOFR 零息利率（连续复利）。
   - $CF_i$：2027-03-28 到 2029-09-28 每半年 2.5，最后一期加本金 100；假设不被赎回。
   - Accrued：计息区间 [最近一次付息日, settlement date)，左闭右开；本例为 [2026-09-28, 2026-11-24)，30/360 计 56 天。
   - 求 $z$：左边随 $z$ 单调递减，唯一解，用 Brent 求根。

   **"Bloomberg shows a different Z-spread. Why?"**

   > "First I'd check the benchmark curve: Treasury or swap versus my SOFR curve. Then the compounding (continuous versus semi-annual), the time convention, the settlement date, clean versus dirty price, and business-day adjustment of the cash-flow dates. Each one can move the number by basis points."

4. OAS

<p>
<img src="images/oas_pricing_flow.svg" alt="OAS 定价流程" width="49%" align="top" style="vertical-align: top;">
<img src="images/why_market_swaption.png" alt="为什么用市场 swaption 校准 σ" width="49%" align="top" style="vertical-align: top;">
</p>

5. Swap

<p align="center"><a href="interactive/swap_demo.html"><img src="images/swap_demo.png" alt="Swap 拖动演示（点击打开）" width="680"></a></p>

<p align="center"><a href="interactive/hw_rate_fan.html"><img src="images/hw_rate_fan.png" alt="利率扇形图：发行人什么时候赎回（点击打开）" width="680"></a></p>

## 2. MBS Pool
