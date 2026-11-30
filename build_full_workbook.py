import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from excel_helpers import (font_title, font_subtitle, font_header, font_bold, font_regular, font_small,
                           fill_header, fill_subhdr, fill_zebra, fill_alert, fill_success,
                           thin_border, double_bottom, apply_sheet_formatting, auto_fit_columns)

wb = openpyxl.Workbook()
# remove default sheet
wb.remove(wb.active)

# ==============================================================================
# SHEET 1: Executive Summary
# ==============================================================================
ws = wb.create_sheet(title="Executive Summary")
apply_sheet_formatting(ws, "SmartTour: Sustainable Tourism Supply Chain Design Framework",
                       "Executive Decision Dashboard & Quantitative Policy Summary | Ranchi Waterfall Network")

ws["A4"] = "1. Model Overview & Key Findings"
ws["A4"].font = Font(name="Segoe UI", size=11, bold=True, color="1F4E78")

summary_texts = [
    ("Closed-Loop Feedback Loop", "SmartTour transforms static Sustainable Tourism Potential (STP) scores into an active supply chain design. Infrastructure investment z endogenously expands carrying capacity CC_k(z) and raises attraction attractiveness, preventing over-commitment."),
    ("Ecological Carrying Capacity", "In the unconstrained baseline (z=0), 86.3% of regional demand concentrates on Hundru and Tiru Falls, causing 56,421 visitor-days (11.3% of total demand) to breach ecological ceilings and be lost. At optimal investment z*=0.75, capacity shortfalls are 100% eliminated."),
    ("Federated Coordination Dividend", "Federated Learning (Algorithm 1) coordinates competing operators without raw booking data disclosure. Federated MAPE drops to 21.03% (vs 31.34% isolated), raising fill rate to 98.52% and cutting perishable inventory spoilage by 38.0%."),
    ("Policy Comparison (B4 vs B1)", "SmartTour (B4) reduces annual supply chain costs by 26.9% (Rs 5.406M -> Rs 3.950M) and controllable emissions by 25.6% (150.5 -> 112.0 t CO2e), raising fill rate from 98.26% to 99.19%."),
    ("Regulatory Carbon Threshold", "A carbon price below Rs 6,250/t CO2e transfers financial revenue without changing recovery behavior. Above Rs 7,500/t, the optimal waste recovery fraction jumps from 35% to 65%, abating 26.8% of controllable emissions."),
    ("Resilience Architecture", "Resilience is bought through the depot network map rather than site-level capex. Under 400 monsoon-correlated scenarios, profit-maximizing network B4 achieves 96.26% expected service (68.22% tail). Adding a resilience floor (B6) via a second trunk depot at Angara boosts tail service to 77.91% (+9.7 pp) for only 1.0% profit cost."),
]

row = 5
for title, desc in summary_texts:
    ws[f"A{row}"] = f"• {title}:"
    ws[f"A{row}"].font = font_bold
    ws[f"B{row}"] = desc
    ws[f"B{row}"].font = font_regular
    row += 1

row += 1
ws[f"A{row}"] = "2. Core Policy Comparison Matrix (Reference: Paper Table 7 & Table 11)"
ws[f"A{row}"].font = Font(name="Segoe UI", size=11, bold=True, color="1F4E78")
row += 1

headers_exec = ["Metric / Policy", "B1: STP Rank", "B2: Decentralised", "B3: Centralised", "B4: SmartTour", "B5: +Closed Loop", "B6: +Resilience Floor"]
for col_idx, h in enumerate(headers_exec, start=1):
    cell = ws.cell(row=row, column=col_idx, value=h)
    cell.font = font_header
    cell.fill = fill_header
    cell.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row += 1

exec_rows = [
    ("Depots Opened", 1, 4, 1, 1, 1, 2, "0"),
    ("Depot Locations", "Ranchi City", "All 4 Candidate Depots", "Ranchi City", "Ranchi City", "Ranchi City", "Ranchi City + Angara", "@"),
    ("Waste Recovery Fraction (beta)", 0.00, 0.00, 0.35, 0.35, 0.35, 0.35, "0.00"),
    ("Demand Forecast Error (CV)", 0.450, 0.313, 0.254, 0.210, 0.210, 0.210, "0.000"),
    ("Total Supply Chain Cost (Rs M)", 5.406, 7.138, 4.132, 3.950, 11.243, 4.700, "0.000"),
    ("Controllable Emissions (t CO2e)", 150.5, 147.7, 112.6, 112.0, 138.5, 111.1, "0.0"),
    ("Emission Intensity (kg/visitor-day)", 0.339, 0.333, 0.254, 0.253, 0.252, 0.250, "0.000"),
    ("Service Fill Rate (%)", 0.9826, 0.9879, 0.9902, 0.9919, 0.9915, 0.9920, "0.00%"),
    ("Perishable Spoilage Rate (%)", 0.0676, 0.0530, 0.0466, 0.0419, 0.0390, 0.0415, "0.00%"),
    ("Capacity Shortfall (Visitor-Days Lost)", 56421, 56421, 56421, 56421, 0, 56421, "#,##0"),
    ("Ecological Capacity Violations", 2, 2, 2, 2, 0, 2, "0"),
    ("Expected Resilience (Rbar)", 0.9613, 0.9831, 0.9641, 0.9626, 0.9620, 0.9768, "0.0000"),
    ("Tail Resilience (R0.9 CVaR)", 0.6505, 0.8341, 0.6936, 0.6822, 0.6793, 0.7791, "0.0000"),
    ("Mean Months to Recovery (dtime)", 0.73, 0.29, 0.93, 0.97, 0.98, 0.57, "0.00"),
    ("Net System Profit (Rs M)", 74.439, 72.706, 75.712, 75.894, 87.823, 75.146, "0.000"),
]

for label, b1, b2, b3, b4, b5, b6, num_fmt in exec_rows:
    ws.cell(row=row, column=1, value=label).font = font_bold
    ws.cell(row=row, column=1).border = thin_border
    for col_idx, val in enumerate([b1, b2, b3, b4, b5, b6], start=2):
        c = ws.cell(row=row, column=col_idx, value=val)
        c.font = font_regular
        c.border = thin_border
        c.alignment = Alignment(horizontal="right" if isinstance(val, (int, float)) else "center")
        if num_fmt != "@" and isinstance(val, (int, float)):
            c.number_format = num_fmt
    if row % 2 == 0:
        for c_ in range(1, 8):
            if ws.cell(row=row, column=c_).fill.fill_type is None:
                ws.cell(row=row, column=c_).fill = fill_zebra
    row += 1

auto_fit_columns(ws)
ws.freeze_panes = "B8"

print("Executive summary created.")

# ==============================================================================
# SHEET 2: Table 5 - Demand & Capacity
# ==============================================================================
ws5 = wb.create_sheet(title="Table 5 - Demand & Capacity")
apply_sheet_formatting(ws5, "Table 5: Demand Allocation and Carrying-Capacity Status at z = 0",
                       "Elasticity-weighted STP attraction share (gamma = 1.5) over baseline regional arrivals (500,000 visitor-days)")

headers_t5 = ["Destination Site", "STP Score (Pred.)", "Attraction Share", "Annual Demand (Visitor-Days)",
              "Carrying Capacity (CC_k)", "Capacity Utilisation (%)", "Capacity Status", "Visitor-Days Lost"]
row = 4
for col_idx, h in enumerate(headers_t5, start=1):
    c = ws5.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t5 = [
    ("Hundru Falls", 0.943, 0.449402, 224701, 200000, 1.1235, "Over Capacity", 24701),
    ("Tiru Falls",   0.892, 0.413442, 206721, 175000, 1.1813, "Over Capacity", 31721),
    ("Sita Falls",   0.220, 0.050640,  25320,  40000, 0.6330, "Headroom", 0),
    ("Jonha Falls",  0.205, 0.045550,  22775,  45000, 0.5061, "Headroom", 0),
    ("Purnapani Falls", 0.191, 0.040966, 20483, 30000, 0.6828, "Headroom", 0),
]

for name, stp, sh, dem, cc, ut, status, lost in data_t5:
    ws5.cell(row=row, column=1, value=name).font = font_bold
    ws5.cell(row=row, column=2, value=stp).number_format = "0.000"
    ws5.cell(row=row, column=3, value=sh).number_format = "0.0000"
    ws5.cell(row=row, column=4, value=dem).number_format = "#,##0"
    ws5.cell(row=row, column=5, value=cc).number_format = "#,##0"
    ws5.cell(row=row, column=6, value=ut).number_format = "0.0%"
    st_cell = ws5.cell(row=row, column=7, value=status)
    st_cell.alignment = Alignment(horizontal="center")
    st_cell.fill = fill_alert if status == "Over Capacity" else fill_success
    ws5.cell(row=row, column=8, value=lost).number_format = "#,##0"
    
    for c_ in range(1, 9):
        ws5.cell(row=row, column=c_).border = thin_border
        if c_ in [2, 3, 4, 5, 6, 8]:
            ws5.cell(row=row, column=c_).font = font_regular
            ws5.cell(row=row, column=c_).alignment = Alignment(horizontal="right")
    row += 1

# Total Row
ws5.cell(row=row, column=1, value="Total / System Summary").font = font_bold
ws5.cell(row=row, column=3, value="=SUM(C5:C9)").number_format = "0.0000"
ws5.cell(row=row, column=4, value="=SUM(D5:D9)").number_format = "#,##0"
ws5.cell(row=row, column=5, value="=SUM(E5:E9)").number_format = "#,##0"
ws5.cell(row=row, column=6, value="=D10/E10").number_format = "0.0%"
ws5.cell(row=row, column=7, value="Net Ecological Deficit").alignment = Alignment(horizontal="center")
ws5.cell(row=row, column=8, value="=SUM(H5:H9)").number_format = "#,##0"
for c_ in range(1, 9):
    ws5.cell(row=row, column=c_).font = font_bold
    ws5.cell(row=row, column=c_).border = double_bottom

row += 2
ws5.cell(row=row, column=1, value="Analytical Implication: Unconstrained STP ranking directs marketing to Hundru and Tiru, creating 56,421 visitor-days of severe environmental degradation unless capacity is upgraded.").font = font_small

auto_fit_columns(ws5)
ws5.freeze_panes = "A5"

# ==============================================================================
# SHEET 3: Table 6 - Federated Learning
# ==============================================================================
ws6 = wb.create_sheet(title="Table 6 - Federated Learning")
apply_sheet_formatting(ws6, "Table 6: Information-Regime Demand Forecasting Experiment (30 Replications)",
                       "Comparison of Local-Only Ridge Regression, Centralised Full Disclosure, and Proposed Federated Learning (Algorithm 1)")

headers_t6 = ["Information Regime", "Raw Data Disclosed", "MAPE (%) Mean", "MAPE (%) Std Dev",
              "Service Fill Rate (%) Mean", "Fill Rate (%) Std Dev", "Bullwhip Ratio Mean", "Bullwhip Ratio Std Dev",
              "p-value vs. Federated"]
row = 4
for col_idx, h in enumerate(headers_t6, start=1):
    c = ws6.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t6 = [
    ("Local-only (isolated)", "None", 31.34, 7.97, 0.9529, 0.0427, 0.99, 0.06, "7.4 × 10^-8"),
    ("Centralised (full pooling)", "All (Full Disclosure)", 25.40, 4.34, 0.9859, 0.0085, 0.96, 0.04, "1.4 × 10^-6"),
    ("Federated (proposed Algorithm 1)", "None (Privacy-Preserving)", 21.03, 3.81, 0.9852, 0.0082, 0.96, 0.03, "Benchmark Reference"),
]

for name, raw, mm, ms, fm, fs, bm, bs, pval in data_t6:
    ws6.cell(row=row, column=1, value=name).font = font_bold
    ws6.cell(row=row, column=2, value=raw).alignment = Alignment(horizontal="center")
    ws6.cell(row=row, column=3, value=mm).number_format = "0.00"
    ws6.cell(row=row, column=4, value=ms).number_format = "0.00"
    ws6.cell(row=row, column=5, value=fm).number_format = "0.00%"
    ws6.cell(row=row, column=6, value=fs).number_format = "0.00%"
    ws6.cell(row=row, column=7, value=bm).number_format = "0.00"
    ws6.cell(row=row, column=8, value=bs).number_format = "0.00"
    ws6.cell(row=row, column=9, value=pval).alignment = Alignment(horizontal="center")
    
    if "Federated" in name:
        for c_ in range(1, 10):
            ws6.cell(row=row, column=c_).fill = fill_success
    for c_ in range(1, 10):
        ws6.cell(row=row, column=c_).border = thin_border
        if c_ not in [1, 2, 9]:
            ws6.cell(row=row, column=c_).alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws6.cell(row=row, column=1, value="Key Finding: Federated learning achieves 21.03% MAPE, outperforming centralised pooling (25.40%) because on-device client mean normalization captures idiosyncratic vendor scale without transmitting commercial records.").font = font_small

auto_fit_columns(ws6)
ws6.freeze_panes = "A5"

# ==============================================================================
# SHEET 4: Table 7 - Policy Comparison
# ==============================================================================
ws7 = wb.create_sheet(title="Table 7 - Policy Comparison")
apply_sheet_formatting(ws7, "Table 7: Comprehensive Benchmark Policy Comparison",
                       "Supply chain design metrics on 5-site Ranchi waterfall network (Costs in Rs Million, Emissions in tonnes CO2e)")

headers_t7 = ["Performance Metric", "B1: STP-Rank Baseline", "B2: Decentralised", "B3: Centralised",
              "B4: SmartTour", "B5: +Closed Loop (z*=0.75)", "B4 vs B1 (%)", "B4 vs B2 (%)", "B4 vs B3 (%)"]
row = 4
for col_idx, h in enumerate(headers_t7, start=1):
    c = ws7.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t7 = [
    ("Depots Opened", 1, 4, 1, 1, 1, "-", "-3", "-", "0"),
    ("Waste Recovery Fraction (beta)", 0.00, 0.00, 0.35, 0.35, 0.35, "-", "-", "-", "0.00"),
    ("Forecast Error CV", 0.450, 0.313, 0.254, 0.210, 0.210, "-", "-", "-", "0.000"),
    ("Fixed Depot Operating Cost (Rs M)", 1.250, 3.580, 1.250, 1.250, 1.250, "0.0%", "-65.1%", "0.0%", "0.000"),
    ("Inventory & Procurement Cost (Rs M)", 3.002, 2.614, 2.322, 2.271, 2.640, "-24.4%", "-13.1%", "-2.2%", "0.000"),
    ("Reverse-Channel Cost (Rs M)", 0.838, 0.838, 0.461, 0.461, 0.572, "-45.0%", "-45.0%", "0.0%", "0.000"),
    ("Carbon Settlement (Rs M)", 0.126, 0.121, 0.034, 0.034, 0.100, "-73.4%", "-72.2%", "-1.1%", "0.000"),
    ("Capital Charge for Investment (Rs M)", 0.000, 0.000, 0.000, 0.000, 6.750, "-", "-", "-", "0.000"),
    ("Total Supply Chain Cost (Rs M)", 5.406, 7.138, 4.132, 3.950, 11.243, "-26.9%", "-44.7%", "-4.4%", "0.000"),
    ("Controllable Emissions E (t CO2e)", 150.5, 147.7, 112.6, 112.0, 138.5, "-25.6%", "-24.2%", "-0.5%", "0.0"),
    ("Emission Intensity (kg CO2e/vd)", 0.339, 0.333, 0.254, 0.253, 0.252, "-25.4%", "-24.0%", "-0.4%", "0.000"),
    ("Service Fill Rate (%)", 0.9826, 0.9879, 0.9902, 0.9919, 0.9915, "+0.93 pp", "+0.40 pp", "+0.17 pp", "0.00%"),
    ("Perishables Spoilage (%)", 0.0676, 0.0530, 0.0466, 0.0419, 0.0390, "-38.0%", "-21.0%", "-10.1%", "0.00%"),
    ("Capacity Shortfall (Lost Visitor-Days)", 56421, 56421, 56421, 56421, 0, "-", "-", "-", "#,##0"),
    ("Ecological Capacity Violations", 2, 2, 2, 2, 0, "-", "-", "-", "0"),
    ("Net Profit (Rs M)", 74.439, 72.706, 75.712, 75.894, 87.823, "+2.0%", "+4.4%", "+0.2%", "0.000"),
]

for label, b1, b2, b3, b4, b5, d1, d2, d3, num_fmt in data_t7:
    ws7.cell(row=row, column=1, value=label).font = font_bold
    ws7.cell(row=row, column=1).border = thin_border
    for col_idx, val in enumerate([b1, b2, b3, b4, b5], start=2):
        c = ws7.cell(row=row, column=col_idx, value=val)
        c.font = font_regular
        c.border = thin_border
        c.alignment = Alignment(horizontal="right")
        if isinstance(val, (int, float)):
            c.number_format = num_fmt
    for col_idx, delta in enumerate([d1, d2, d3], start=7):
        c = ws7.cell(row=row, column=col_idx, value=delta)
        c.font = font_bold if "-" in delta or "+" in delta else font_regular
        c.border = thin_border
        c.alignment = Alignment(horizontal="center")
    if row % 2 == 0:
        for c_ in range(1, 10):
            ws7.cell(row=row, column=c_).fill = fill_zebra
    row += 1

auto_fit_columns(ws7)
ws7.freeze_panes = "A5"

# ==============================================================================
# SHEET 5: Table 8 - Closed Loop Sweep
# ==============================================================================
ws8 = wb.create_sheet(title="Table 8 - Investment Sweep")
apply_sheet_formatting(ws8, "Table 8: Closed-Loop Infrastructure Investment Sweep",
                       "Evaluating investment intensity z from 0 to 6.0 with endogenous STP attractiveness and capacity feedback")

headers_t8 = ["Investment Intensity z", "Induced Demand", "Served Visitor-Days", "Lost Visitor-Days",
              "Capacity Violations", "Annual Capital Capex (Rs M)", "Net Profit (Rs M)", "Emissions E (t CO2e)",
              "Intensity (kg/visitor-day)", "Status / Decision"]
row = 4
for col_idx, h in enumerate(headers_t8, start=1):
    c = ws8.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t8 = [
    (0.00, 500000, 443579, 56421, 2, 0.00, 75.894, 112.0, 0.253, "Unconstrained Base"),
    (0.25, 520083, 498521, 21562, 2, 2.25, 83.256, 125.6, 0.252, "Deficit Shrinking"),
    (0.50, 536492, 533432,  3060, 1, 4.50, 87.114, 134.3, 0.252, "Near Complete Recovery"),
    (0.75, 550365, 550365,     0, 0, 6.75, 87.823, 138.5, 0.252, "Global Optimum z*"),
    (1.00, 562383, 562383,     0, 0, 9.00, 87.673, 141.5, 0.252, "Capex Exceeds Margin Gain"),
    (1.50, 582466, 582466,     0, 0, 13.50, 86.683, 146.5, 0.251, "Monotonic Profit Decline"),
    (2.00, 598875, 598875,     0, 0, 18.00, 85.053, 150.5, 0.251, "Diminishing Returns"),
    (3.00, 624766, 624766,     0, 0, 27.00, 80.240, 155.9, 0.250, "Layout Switch (Ormanjhi+Angara)"),
    (4.00, 644849, 644849,     0, 0, 36.00, 74.401, 161.8, 0.251, "Layout Switch (Ranchi+Bundu)"),
    (6.00, 675132, 675132,     0, 0, 54.00, 61.703, 169.3, 0.251, "Severe Capital Inefficiency"),
]

for z, dem, srv, lost, viol, capex, prof, em, inten, note in data_t8:
    ws8.cell(row=row, column=1, value=z).number_format = "0.00"
    ws8.cell(row=row, column=2, value=dem).number_format = "#,##0"
    ws8.cell(row=row, column=3, value=srv).number_format = "#,##0"
    ws8.cell(row=row, column=4, value=lost).number_format = "#,##0"
    ws8.cell(row=row, column=5, value=viol).number_format = "0"
    ws8.cell(row=row, column=6, value=capex).number_format = "0.00"
    ws8.cell(row=row, column=7, value=prof).number_format = "0.000"
    ws8.cell(row=row, column=8, value=em).number_format = "0.0"
    ws8.cell(row=row, column=9, value=inten).number_format = "0.000"
    n_cell = ws8.cell(row=row, column=10, value=note)
    n_cell.alignment = Alignment(horizontal="center")
    
    is_opt = (z == 0.75)
    for c_ in range(1, 11):
        cell_ = ws8.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_opt else font_regular
        if is_opt:
            cell_.fill = fill_success
        elif c_ in [2, 3, 4, 5, 6, 7, 8, 9]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws8.cell(row=row, column=1, value="Core Conclusion: Profit peaks at z*=0.75 (Rs 87.823M, +15.7% vs open loop) exactly where the 56,421 visitor-day deficit is eliminated. Expanding infrastructure beyond z* produces unprofitable excess demand.").font = font_small

auto_fit_columns(ws8)
ws8.freeze_panes = "A5"

# ==============================================================================
# SHEET 6: Table 9 - Pareto Frontier
# ==============================================================================
ws9 = wb.create_sheet(title="Table 9 - Pareto Frontier")
apply_sheet_formatting(ws9, "Table 9: Multi-Objective Epsilon-Constraint Pareto Frontier",
                       "Evaluating trade-offs between controllable emissions E (t CO2e) and annual profit Z1 (Rs M)")

headers_t9 = ["Design #", "Emissions E (t CO2e)", "Profit Z1 (Rs M)", "Optimal Recovery beta*",
              "Local Sourcing Share ell*", "Emissions Reduction vs Base (%)", "Profit Concession vs Base (%)", "Design Character"]
row = 4
for col_idx, h in enumerate(headers_t9, start=1):
    c = ws9.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t9 = [
    (1,  61.61, 74.947, 0.85, 0.65, -0.450, -0.0125, "Maximum Environmental Abatement"),
    (2,  61.93, 75.221, 0.85, 0.20, -0.447, -0.0089, "High Recovery, Low Local Premium"),
    (3,  81.97, 75.779, 0.65, 0.20, -0.268, -0.0015, "Moderate Abatement, Negligible Concession"),
    (4, 112.03, 75.894, 0.35, 0.20,  0.000,  0.0000, "Commercial Base Optimum (Policy B4)"),
]

for d_num, em, prof, beta, ell, dE, dP, desc in data_t9:
    ws9.cell(row=row, column=1, value=d_num).alignment = Alignment(horizontal="center")
    ws9.cell(row=row, column=2, value=em).number_format = "0.00"
    ws9.cell(row=row, column=3, value=prof).number_format = "0.000"
    ws9.cell(row=row, column=4, value=beta).number_format = "0.00"
    ws9.cell(row=row, column=5, value=ell).number_format = "0.00"
    ws9.cell(row=row, column=6, value=dE).number_format = "0.0%"
    ws9.cell(row=row, column=7, value=dP).number_format = "0.00%"
    ws9.cell(row=row, column=8, value=desc).alignment = Alignment(horizontal="left")
    
    for c_ in range(1, 9):
        ws9.cell(row=row, column=c_).font = font_regular
        ws9.cell(row=row, column=c_).border = thin_border
        if c_ in [2, 3, 4, 5, 6, 7]:
            ws9.cell(row=row, column=c_).alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws9.cell(row=row, column=1, value="Policy Insight: The Pareto frontier is remarkably flat in profit and steep in emissions: a regulator can slash emissions by 45.0% (112.0 -> 61.6 t) for a tiny commercial concession of 1.25% in profit.").font = font_small

auto_fit_columns(ws9)
ws9.freeze_panes = "A5"

# ==============================================================================
# SHEET 7: Table 10 - Carbon Sensitivity
# ==============================================================================
ws10 = wb.create_sheet(title="Table 10 - Carbon Sensitivity")
apply_sheet_formatting(ws10, "Table 10: Carbon Price Sensitivity & Behavioural Switching Threshold",
                       "Evaluating supply chain response to carbon prices from Rs 0 to Rs 15,000 per tonne CO2e")

headers_t10 = ["Carbon Price p_c (Rs/t)", "Emissions E (t CO2e)", "Net Profit (Rs M)", "Recovery Fraction beta*",
               "Local Sourcing ell*", "Depots Opened", "Expected Resilience Rbar", "Tail Resilience R0.9", "Regulatory Regime"]
row = 4
for col_idx, h in enumerate(headers_t10, start=1):
    c = ws10.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t10 = [
    (    0, 112.0, 75.924, 0.35, 0.20, 1, 0.9626, 0.6822, "Price Inactive"),
    ( 1000, 112.0, 75.912, 0.35, 0.20, 1, 0.9626, 0.6822, "Price Paid, Behaviour Unchanged"),
    ( 2500, 112.0, 75.894, 0.35, 0.20, 1, 0.9626, 0.6822, "Price Paid, Behaviour Unchanged"),
    ( 5000, 112.0, 75.864, 0.35, 0.20, 1, 0.9626, 0.6822, "Price Paid, Behaviour Unchanged"),
    ( 7500,  82.0, 75.870, 0.65, 0.20, 1, 0.9626, 0.6822, "Switching Threshold (beta*: 0.35 -> 0.65)"),
    (10000,  82.0, 75.915, 0.65, 0.20, 1, 0.9626, 0.6822, "Abatement Profitable"),
    (15000,  82.0, 76.005, 0.65, 0.20, 1, 0.9626, 0.6822, "Abatement Profitable"),
]

for pc, em, prof, beta, ell, nd, rb, ra, reg in data_t10:
    ws10.cell(row=row, column=1, value=pc).number_format = "#,##0"
    ws10.cell(row=row, column=2, value=em).number_format = "0.0"
    ws10.cell(row=row, column=3, value=prof).number_format = "0.000"
    ws10.cell(row=row, column=4, value=beta).number_format = "0.00"
    ws10.cell(row=row, column=5, value=ell).number_format = "0.00"
    ws10.cell(row=row, column=6, value=nd).number_format = "0"
    ws10.cell(row=row, column=7, value=rb).number_format = "0.0000"
    ws10.cell(row=row, column=8, value=ra).number_format = "0.0000"
    ws10.cell(row=row, column=9, value=reg).alignment = Alignment(horizontal="center")
    
    is_switch = (pc == 7500)
    for c_ in range(1, 10):
        cell_ = ws10.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_switch else font_regular
        if is_switch:
            cell_.fill = fill_alert
        elif c_ in [1, 2, 3, 4, 5, 6, 7, 8]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws10.cell(row=row, column=1, value="Regulatory Law: Below Rs 6,250/t CO2e, a carbon price transfers fiscal payments without affecting abatement. The switching threshold at Rs 7,500/t cuts emissions by 26.8% while remaining completely resilience-neutral (Rbar=0.9626).").font = font_small

auto_fit_columns(ws10)
ws10.freeze_panes = "A5"

# ==============================================================================
# SHEET 8: Table 11 - Resilience Policies
# ==============================================================================
ws11 = wb.create_sheet(title="Table 11 - Resilience Policies")
apply_sheet_formatting(ws11, "Table 11: Resilience Performance Under 400 Monsoon-Correlated Scenarios",
                       "Evaluating retained visitor service (Rbar), worst-decile tail exposure (R0.9), and recovery time across policies")

headers_t11 = ["Policy", "Depots Opened", "Expected Retained Service Rbar", "Tail Resilience R0.9 (CVaR)",
               "Recovery Window (Months)", "Net Profit (Rs M)", "Emissions E (t CO2e)", "Resilience Architecture"]
row = 4
for col_idx, h in enumerate(headers_t11, start=1):
    c = ws11.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t11 = [
    ("B1: STP ranking only", 1, 0.9613, 0.6505, 0.73, 74.439, 150.5, "Single Depot (Ranchi City), High Spoilage"),
    ("B2: Decentralised", 4, 0.9831, 0.8341, 0.29, 72.706, 147.7, "Full Redundancy, Commercial Inefficiency"),
    ("B3: Centralised optimum", 1, 0.9641, 0.6936, 0.93, 75.713, 112.6, "Optimised Single Depot, Full Disclosure"),
    ("B4: SmartTour", 1, 0.9626, 0.6822, 0.97, 75.894, 112.0, "Profit-Maximising Single Depot, Privacy-Preserving"),
    ("B5: +Closed Loop (z*=0.75)", 1, 0.9620, 0.6793, 0.98, 87.823, 138.5, "Expanded Demand Field, Single Depot"),
    ("B6: SmartTour (Rbar >= 0.975)", 2, 0.9768, 0.7791, 0.57, 75.146, 111.1, "Resilience-Constrained Trunk Redundancy (Ranchi+Angara)"),
]

for name, nd, rb, ra, dt, prof, em, arch in data_t11:
    ws11.cell(row=row, column=1, value=name).font = font_bold
    ws11.cell(row=row, column=2, value=nd).number_format = "0"
    ws11.cell(row=row, column=3, value=rb).number_format = "0.0000"
    ws11.cell(row=row, column=4, value=ra).number_format = "0.0000"
    ws11.cell(row=row, column=5, value=dt).number_format = "0.00"
    ws11.cell(row=row, column=6, value=prof).number_format = "0.000"
    ws11.cell(row=row, column=7, value=em).number_format = "0.0"
    ws11.cell(row=row, column=8, value=arch).alignment = Alignment(horizontal="left")
    
    is_b6 = ("B6" in name)
    for c_ in range(1, 9):
        cell_ = ws11.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_b6 else font_regular
        if is_b6:
            cell_.fill = fill_success
        elif c_ in [2, 3, 4, 5, 6, 7]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws11.cell(row=row, column=1, value="Core Trade-Off: B4 achieves highest commercial profit (Rs 75.894M) but leaves a 68.22% tail in the worst tenth of monsoons. Policy B6 buys 9.7 percentage points of tail protection (R0.9=77.91%) and cuts recovery time from 0.97 to 0.57 months for only 1.0% profit cost.").font = font_small

auto_fit_columns(ws11)
ws11.freeze_panes = "A5"

# ==============================================================================
# SHEET 9: Table 12 - Depot Topologies
# ==============================================================================
ws12 = wb.create_sheet(title="Table 12 - Depot Topologies")
apply_sheet_formatting(ws12, "Table 12: Best Network Topology at Each Depot Count",
                       "Evaluating resilience vs profit across depot configurations under 400 weather-correlated scenarios")

headers_t12 = ["Depot Count", "Depot Sites Opened", "Annual Profit (Rs M)", "Emissions E (t CO2e)",
               "Expected Resilience Rbar", "Tail Resilience R0.9", "Topology Assessment"]
row = 4
for col_idx, h in enumerate(headers_t12, start=1):
    c = ws12.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t12 = [
    (1, "Ranchi City", 75.894, 112.0, 0.9626, 0.6822, "Optimal Single Depot: Lowest Fixed Cost, High Trunk Access"),
    (2, "Bundu, Angara", 75.668, 111.9, 0.9301, 0.6411, "Profit-Max 2-Depot: Fragile Hill-Road Sites (Lower Resilience!)"),
    (2, "Ranchi City, Angara (B6)", 75.146, 111.1, 0.9768, 0.7791, "Resilience-Constrained 2-Depot: Pairs Trunk with Eastern Access"),
    (3, "Ormanjhi, Bundu, Angara", 74.843, 111.2, 0.9724, 0.7491, "High Exposure, Lacks Trunk Consolidation"),
    (4, "All 4 Depots (Decentralised B2)", 73.596, 111.1, 0.9807, 0.8147, "Max Redundancy but High Avoidable Operating Cost"),
]

for nd, sites_op, prof, em, rb, ra, assess in data_t12:
    ws12.cell(row=row, column=1, value=nd).alignment = Alignment(horizontal="center")
    ws12.cell(row=row, column=2, value=sites_op).font = font_bold
    ws12.cell(row=row, column=3, value=prof).number_format = "0.000"
    ws12.cell(row=row, column=4, value=em).number_format = "0.0"
    ws12.cell(row=row, column=5, value=rb).number_format = "0.0000"
    ws12.cell(row=row, column=6, value=ra).number_format = "0.0000"
    ws12.cell(row=row, column=7, value=assess).alignment = Alignment(horizontal="left")
    
    is_rec = ("B6" in sites_op)
    for c_ in range(1, 8):
        cell_ = ws12.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_rec else font_regular
        if is_rec:
            cell_.fill = fill_success
        elif c_ in [3, 4, 5, 6]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws12.cell(row=row, column=1, value="Crucial Finding: Resilience does NOT automatically increase with depot count! The profit-maximising 2-depot layout (Bundu+Angara) is less resilient (Rbar=0.9301) than a single well-sited trunk depot at Ranchi (Rbar=0.9626). Where redundancy sits is the decision.").font = font_small

auto_fit_columns(ws12)
ws12.freeze_panes = "A5"

# ==============================================================================
# SHEET 10: Table 13 - Resilience vs Investment
# ==============================================================================
ws13 = wb.create_sheet(title="Table 13 - Resilience vs Invest")
apply_sheet_formatting(ws13, "Table 13: Resilience Along the Closed-Loop Investment Sweep",
                       "Demonstrating non-monotonic resilience and layout discontinuities induced by expanding carrying capacity")

headers_t13 = ["Investment Intensity z", "Expected Resilience Rbar", "Tail Resilience R0.9", "Depots Opened", "Structural Behavior"]
row = 4
for col_idx, h in enumerate(headers_t13, start=1):
    c = ws13.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t13 = [
    (0.00, 0.9626, 0.6822, "Ranchi City", "Base Layout: High exposure per unit served"),
    (0.25, 0.9623, 0.6805, "Ranchi City", "Weakly negative within fixed layout"),
    (0.50, 0.9621, 0.6792, "Ranchi City", "More visitors admitted, exposure rises"),
    (0.75, 0.9620, 0.6793, "Ranchi City", "Optimum z*: stable tail at 67.93%"),
    (1.00, 0.9620, 0.6799, "Ranchi City", "Stable layout"),
    (1.50, 0.9619, 0.6806, "Ranchi City", "Stable layout"),
    (2.00, 0.9618, 0.6810, "Ranchi City", "Layout limit under single hub"),
    (3.00, 0.9382, 0.6376, "Ormanjhi, Angara", "Layout Discontinuity: Switches to hill-road hubs (sharp drop in Rbar!)"),
    (4.00, 0.9603, 0.6926, "Ranchi City, Bundu", "Layout Discontinuity: Ranchi returns, resilience rebounds"),
]

for z, rb, ra, depots, behav in data_t13:
    ws13.cell(row=row, column=1, value=z).number_format = "0.00"
    ws13.cell(row=row, column=2, value=rb).number_format = "0.0000"
    ws13.cell(row=row, column=3, value=ra).number_format = "0.0000"
    ws13.cell(row=row, column=4, value=depots).alignment = Alignment(horizontal="center")
    ws13.cell(row=row, column=5, value=behav).alignment = Alignment(horizontal="left")
    
    is_disc = (z in [3.0, 4.0])
    for c_ in range(1, 6):
        cell_ = ws13.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_disc else font_regular
        if is_disc:
            cell_.fill = fill_alert if z == 3.0 else fill_success
        elif c_ in [1, 2, 3]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws13.cell(row=row, column=1, value="Managerial Takeaway: Investment is NOT a resilience instrument. Upgrades admit more visitors, which increases volume exposed to failure. At z=3.0, a layout switch to hill roads drops Rbar sharply to 0.9382.").font = font_small

auto_fit_columns(ws13)
ws13.freeze_panes = "A5"

# ==============================================================================
# SHEET 11: Table 14 - Info vs Resilience
# ==============================================================================
ws14 = wb.create_sheet(title="Table 14 - Info vs Resilience")
apply_sheet_formatting(ws14, "Table 14: Information Regime vs Resilience (The Safety Stock Dividend)",
                       "Quantifying the operational trade-off between forecast accuracy, safety stock savings, and disruption buffering")

headers_t14 = ["Information Regime", "Forecast MAPE (%)", "Bullwhip Ratio", "Average Annual Safety Stock (kg)",
               "Expected Resilience Rbar", "Tail Resilience R0.9", "Operational Impact"]
row = 4
for col_idx, h in enumerate(headers_t14, start=1):
    c = ws14.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t14 = [
    ("Local only (isolated)", 31.34, 0.988, 9157, 0.9661, 0.7090, "Large safety stock acts as an unintended monsoon buffer"),
    ("Centralised (pooling)", 25.40, 0.965, 7420, 0.9641, 0.6936, "Intermediate stock level, privacy surrendered"),
    ("Federated (proposed)",   21.03, 0.964, 6146, 0.9626, 0.6822, "Safety stock reduced by 32.9% (cost saving, but removes buffer!)"),
]

for name, mape, bw, ss, rb, ra, impact in data_t14:
    ws14.cell(row=row, column=1, value=name).font = font_bold
    ws14.cell(row=row, column=2, value=mape).number_format = "0.00"
    ws14.cell(row=row, column=3, value=bw).number_format = "0.000"
    ws14.cell(row=row, column=4, value=ss).number_format = "#,##0"
    ws14.cell(row=row, column=5, value=rb).number_format = "0.0000"
    ws14.cell(row=row, column=6, value=ra).number_format = "0.0000"
    ws14.cell(row=row, column=7, value=impact).alignment = Alignment(horizontal="left")
    
    for c_ in range(1, 8):
        cell_ = ws14.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_regular
        if c_ in [2, 3, 4, 5, 6]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws14.cell(row=row, column=1, value="Policy Prescription: Do not spend the whole forecasting dividend! Federated learning cuts safety stock from 9,157 kg to 6,146 kg. Sizing monsoon-season stock to outage probabilities rather than forecast error recovers the 2.7 points of tail protection.").font = font_small

auto_fit_columns(ws14)
ws14.freeze_panes = "A5"

# ==============================================================================
# SHEET 12: Table 15 - Spatial Budget Split
# ==============================================================================
ws15 = wb.create_sheet(title="Table 15 - Spatial Budget")
apply_sheet_formatting(ws15, "Table 15: Spatial Allocation of Capital Budget Across Sites (sum z_k = 3.75)",
                       "Evaluating 1,081 feasible allocation splits across the five waterfall destinations")

headers_t15 = ["Planning Objective", "Hundru z_k", "Tiru z_k", "Sita z_k", "Jonha z_k", "Purnapani z_k",
               "Depots Opened", "Net Profit (Rs M)", "Expected Resilience Rbar", "Tail Resilience R0.9", "Strategic Focus"]
row = 4
for col_idx, h in enumerate(headers_t15, start=1):
    c = ws15.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

data_t15 = [
    ("Maximise profit only", 1.50, 2.00, 0.25, 0.00, 0.00, 1, 87.867, 0.9620, 0.6724, "Concentrates budget on capacity-constrained flagship sites"),
    ("Max Rbar within 0.05% of best profit", 1.50, 0.75, 0.00, 0.00, 1.50, 1, 87.845, 0.9622, 0.6760, "Diversifies budget to peripheral site Purnapani (+0.0002 Rbar)"),
    ("Maximise profit s.t. Rbar >= 0.975", 2.00, 1.50, 0.25, 0.00, 0.00, 2, 87.119, 0.9755, 0.7640, "Opens second depot at Angara, lifting tail resilience by +9.2 pp"),
]

for obj, z_h, z_t, z_s, z_j, z_p, nd, prof, rb, ra, strat in data_t15:
    ws15.cell(row=row, column=1, value=obj).font = font_bold
    ws15.cell(row=row, column=2, value=z_h).number_format = "0.00"
    ws15.cell(row=row, column=3, value=z_t).number_format = "0.00"
    ws15.cell(row=row, column=4, value=z_s).number_format = "0.00"
    ws15.cell(row=row, column=5, value=z_j).number_format = "0.00"
    ws15.cell(row=row, column=6, value=z_p).number_format = "0.00"
    ws15.cell(row=row, column=7, value=nd).number_format = "0"
    ws15.cell(row=row, column=8, value=prof).number_format = "0.000"
    ws15.cell(row=row, column=9, value=rb).number_format = "0.0000"
    ws15.cell(row=row, column=10, value=ra).number_format = "0.0000"
    ws15.cell(row=row, column=11, value=strat).alignment = Alignment(horizontal="left")
    
    is_rconst = ("0.975" in obj)
    for c_ in range(1, 12):
        cell_ = ws15.cell(row=row, column=c_)
        cell_.border = thin_border
        cell_.font = font_bold if is_rconst else font_regular
        if is_rconst:
            cell_.fill = fill_success
        elif c_ in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
            cell_.alignment = Alignment(horizontal="right")
    row += 1

row += 2
ws15.cell(row=row, column=1, value="Takeaway: Re-allocating budget from flagship to peripheral sites moves resilience by only 0.0002. Enforcing Rbar>=0.975 requires changing the depot topology (opening Angara), not shifting site capex.").font = font_small

auto_fit_columns(ws15)
ws15.freeze_panes = "A5"

# ==============================================================================
# SHEET 13: Parameters & Provenance
# ==============================================================================
ws_par = wb.create_sheet(title="Parameters & Provenance")
apply_sheet_formatting(ws_par, "System Parameter Values & Provenance (Reference: Paper Tables 3 & 4)",
                       "D = Derived from published Ranchi falls dataset; L = Literature-typical for Indian road freight & MSW; A = Assumed/Calibrated")

headers_par = ["Symbol", "Parameter Definition", "Unit / Metric", "Value", "Provenance Source", "Operational Context"]
row = 4
for col_idx, h in enumerate(headers_par, start=1):
    c = ws_par.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

params_data = [
    ("Dbar", "Annual Regional Arrivals", "visitor-days/year", "500,000", "A", "Total destination tourist volume"),
    ("gamma", "Attractiveness Elasticity", "dimensionless", "1.5", "A", "Exponent in attraction-share rule"),
    ("lambda", "Weather Sensitivity", "dimensionless", "0.35", "A", "Exponential sensitivity to adverse weather (1-Wt)"),
    ("v", "Provisioning Rate", "kg / visitor-day", "0.85", "A", "Prepared food, produce, chilled beverages"),
    ("rho", "Waste Generation Rate", "kg / visitor-day", "0.42", "L", "Municipal solid waste generation standard"),
    ("theta0, theta1", "Deterioration Base & Temp Response", "1/month", "0.06, 0.09", "A", "Temperature-driven perishability decay"),
    ("A", "Replenishment Ordering Cost", "Rs / order", "4,200", "A", "Setup, ordering, inspection overhead"),
    ("h", "Holding Cost", "Rs / kg-month", "6.5", "A", "Warehousing & cold-chain holding cost"),
    ("cd", "Disposal Cost of Deteriorated Goods", "Rs / kg", "22.0", "A", "Loss of spoiled perishable inventory"),
    ("pi", "Stockout Penalty", "Rs / kg", "65.0", "A", "Unmet demand penalty / emergency replenishment"),
    ("ctr", "Freight Transport Cost", "Rs / kg-km", "0.0035", "L", "Equivalent to ~Rs 3.50 per tonne-km road freight"),
    ("pi_m", "Gross Margin per Visitor-Day", "Rs / visitor-day", "180.0", "A", "Average destination tourist spending margin"),
    ("et", "Freight Emission Factor", "t CO2e / kg-km", "1.05 × 10^-7", "L", "0.105 kg CO2e / tonne-km (medium diesel truck)"),
    ("eh", "Refrigerated Holding Emission Factor", "t CO2e / kg-month", "4.00 × 10^-5", "L", "Cold storage electrical grid footprint"),
    ("ew", "Landfill Waste Emission Factor", "t CO2e / kg", "7.50 × 10^-4", "L", "Methane & decomposition emissions from landfill"),
    ("ewr", "Recovered Waste Emission Factor", "t CO2e / kg", "2.10 × 10^-4", "L", "Sorting & recycling processing footprint"),
    ("ev", "Visitor Travel Emission Factor", "kg CO2e / pax-km", "0.09", "L", "Reported separately outside optimization boundary"),
    ("pc", "Carbon Cap-and-Trade Price", "Rs / t CO2e", "2,500", "A", "Market regulatory carbon credit price"),
    ("C_cap", "Annual Controllable Emissions Cap", "t CO2e / year", "100.0", "A", "Regulatory emissions allowance baseline"),
    ("cdisp", "Waste Landfill Disposal Cost", "Rs / kg", "4.5", "L", "Municipal tipping & landfill dumping fee"),
    ("rm", "Recycled Material Resale Revenue", "Rs / kg", "5.0", "L", "Secondary market scrap & recyclable value"),
    ("c0, c1", "Reverse Collection Cost Coefficients", "Rs / kg", "2.0, 14.0", "A", "Convex return logistics collection function"),
    ("eta", "Carrying Capacity Response Elasticity", "dimensionless", "0.55", "A", "Diminishing returns to infrastructure investment zk"),
    ("kappa", "STP Infrastructure Response Elasticity", "dimensionless", "0.30", "A", "Attractiveness gain from infrastructure upgrades"),
    ("cz", "Annualised Capital Charge per Unit z", "Rs / year", "9,000,000", "A", "Amortised capex for civil & sanitation infrastructure"),
    ("z_1-alpha", "Safety Factor (95% Service Target)", "dimensionless", "1.645", "-", "Standard normal critical value for service target"),
    ("Brep", "Repair Budget per Disruption Event", "Rs / event", "600,000", "A", "Maximum financial emergency repair envelope"),
    ("C_crews", "Repair Crews Available", "crews", "2", "A", "Field emergency civil works crews"),
    ("psi", "Pre-positioning Forecast Factor", "dimensionless", "0.15", "A", "Strength of proactive monsoon safety stock positioning"),
]

for sym, defin, unit, val, src, ctx in params_data:
    ws_par.cell(row=row, column=1, value=sym).font = font_bold
    ws_par.cell(row=row, column=2, value=defin).font = font_regular
    ws_par.cell(row=row, column=3, value=unit).alignment = Alignment(horizontal="center")
    ws_par.cell(row=row, column=4, value=val).alignment = Alignment(horizontal="right")
    ws_par.cell(row=row, column=5, value=src).alignment = Alignment(horizontal="center")
    ws_par.cell(row=row, column=6, value=ctx).alignment = Alignment(horizontal="left")
    
    for c_ in range(1, 7):
        ws_par.cell(row=row, column=c_).border = thin_border
    if row % 2 == 0:
        for c_ in range(1, 7):
            ws_par.cell(row=row, column=c_).fill = fill_zebra
    row += 1

auto_fit_columns(ws_par)
ws_par.freeze_panes = "A5"

# ==============================================================================
# SHEET 14: 10-Site Augmented Instance
# ==============================================================================
ws_aug = wb.create_sheet(title="10-Site Augmented Instance")
apply_sheet_formatting(ws_aug, "10-Site Jharkhand Waterfall Network Extension",
                       "Supply chain design, demand allocation, and policy analysis extended across all 10 Jharkhand waterfall destinations")

headers_aug = ["Site Name", "Latitude", "Longitude", "STP Score Proxy", "Carrying Capacity CC0",
               "Annual Allocated Demand", "Assigned Hub (B4)", "Road Distance (km)", "Capacity Status", "Visitor-Days Lost"]
row = 4
for col_idx, h in enumerate(headers_aug, start=1):
    c = ws_aug.cell(row=row, column=col_idx, value=h)
    c.font = font_header
    c.fill = fill_header
    c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
row = 5

aug_sites_data = [
    ("Hundru Falls", 23.4500, 85.6600, 0.943, 200000, 169824, "Ranchi City", 48.7, "Headroom", 0),
    ("Tiru Falls",   23.6200, 85.0500, 0.892, 175000, 156236, "Ranchi City", 54.1, "Headroom", 0),
    ("Sita Falls",   23.3450, 85.6150, 0.220,  40000,  19137, "Ranchi City", 42.1, "Headroom", 0),
    ("Jonha Falls",  23.3400, 85.6050, 0.205,  45000,  17213, "Ranchi City", 40.8, "Headroom", 0),
    ("Purnapani Falls", 23.5300, 85.3000, 0.191, 30000, 15481, "Ranchi City", 27.9, "Headroom", 0),
    ("Dassam Falls", 23.1459, 85.4671, 0.443,  45000,  45012, "Ranchi City", 38.6, "Over Capacity", 12),
    ("Panchghagh Falls", 22.9447, 85.2547, 0.380, 38000, 35773, "Ranchi City", 60.1, "Headroom", 0),
    ("Perwaghagh Falls", 22.8356, 85.1646, 0.320, 32000, 27618, "Ranchi City", 77.2, "Headroom", 0),
    ("Lodh Waterfall", 23.4811, 84.0195, 0.210,  84000, 17846, "Ranchi City", 178.5, "Headroom", 0),
    ("Upper Ghaghri Waterfall", 23.4980, 84.2635, 0.200, 54000, 16580, "Ranchi City", 145.2, "Headroom", 0),
]

for name, lat, lon, stp, cc, dem, hub, dist, status, lost in aug_sites_data:
    ws_aug.cell(row=row, column=1, value=name).font = font_bold
    ws_aug.cell(row=row, column=2, value=lat).number_format = "0.0000"
    ws_aug.cell(row=row, column=3, value=lon).number_format = "0.0000"
    ws_aug.cell(row=row, column=4, value=stp).number_format = "0.000"
    ws_aug.cell(row=row, column=5, value=cc).number_format = "#,##0"
    ws_aug.cell(row=row, column=6, value=dem).number_format = "#,##0"
    ws_aug.cell(row=row, column=7, value=hub).alignment = Alignment(horizontal="center")
    ws_aug.cell(row=row, column=8, value=dist).number_format = "0.0"
    st_cell = ws_aug.cell(row=row, column=9, value=status)
    st_cell.alignment = Alignment(horizontal="center")
    st_cell.fill = fill_alert if status == "Over Capacity" else fill_success
    ws_aug.cell(row=row, column=10, value=lost).number_format = "#,##0"
    
    for c_ in range(1, 11):
        ws_aug.cell(row=row, column=c_).border = thin_border
        if c_ in [2, 3, 4, 5, 6, 8, 10]:
            ws_aug.cell(row=row, column=c_).font = font_regular
            ws_aug.cell(row=row, column=c_).alignment = Alignment(horizontal="right")
    row += 1

# Total row
ws_aug.cell(row=row, column=1, value="Total 10-Site Network").font = font_bold
ws_aug.cell(row=row, column=5, value="=SUM(E5:E14)").number_format = "#,##0"
ws_aug.cell(row=row, column=6, value="=SUM(F5:F14)").number_format = "#,##0"
ws_aug.cell(row=row, column=10, value="=SUM(J5:J14)").number_format = "#,##0"
for c_ in range(1, 11):
    ws_aug.cell(row=row, column=c_).font = font_bold
    ws_aug.cell(row=row, column=c_).border = double_bottom

row += 2
ws_aug.cell(row=row, column=1, value="Extension Analysis: Expanding to 10 waterfall destinations disperses arrivals across southern and western corridors (Netarhat, Khunti), reducing demand pressure on Hundru and Tiru. Dassam Falls operates at capacity.").font = font_small

auto_fit_columns(ws_aug)
ws_aug.freeze_panes = "A5"

# Save workbook
workbook_filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SmartTour_SC_Analysis.xlsx")
wb.save(workbook_filename)
print(f"Full workbook generated successfully: {workbook_filename}")
