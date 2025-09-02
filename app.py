import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize

# --- Page Configuration ---
st.set_page_config(page_title="Cement Rawmix Optimizer", layout="wide")
st.title("Cement Rawmix Optimizer")
st.markdown("""
This app accepts raw material oxide analyses (rows = oxides, columns = materials),
automatically computes a set of target moduli (LSF, SM, AM) from the current mix,
allows manual target override, optimizes material fractions to meet those targets,
applies manual conversion factors to compute theoretical clinker oxides, and calculates Bogue phases.
""")

# --- Constants ---
OXIDES = ["SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "SO3", "K2O", "Na2O"]
DEFAULT_MATERIALS = ["Limestone", "Clay", "Shale", "Marl", "Laterite", "Bauxite", "Other"]

# --- Example Oxide Table ---
default_data = {
    "Limestone": [0.5,0.01,0.005,50.0,0.1,0.01,0.01,0.05],
    "Clay": [60.0,30.0,5.0,2.5,0.5,0.2,0.1,0.2],
    "Shale": [60.0,20.0,6.0,4.0,1.0,0.2,0.1,0.3],
    "Marl": [30.0,10.0,3.0,25.0,1.0,0.1,0.05,0.2],
    "Laterite": [25.0,35.0,10.0,2.0,5.0,0.1,0.05,0.1],
    "Bauxite": [10.0,50.0,5.0,1.0,0.2,0.01,0.01,0.01],
    "Other": [40.0,20.0,5.0,10.0,1.0,0.1,0.05,0.1]
}
oxide_df = pd.DataFrame(default_data, index=OXIDES)

# --- Upload or Edit Oxide Table ---
st.sidebar.header("Input Options")
uploaded_file = st.sidebar.file_uploader("Upload CSV (rows=oxides, cols=materials)", type=["csv"])
use_example = st.sidebar.checkbox("Use example data", value=True)

if uploaded_file is not None:
    try:
        df_u = pd.read_csv(uploaded_file, index_col=0)
        if set(OXIDES).issubset(df_u.index):
            oxide_df = df_u.loc[OXIDES]
        elif set(OXIDES).issubset(df_u.columns):
            oxide_df = df_u[OXIDES].T
        else:
            st.sidebar.error("CSV must have oxide names as rows or columns: "+", ".join(OXIDES))
    except Exception as e:
        st.sidebar.error(f"Error reading CSV: {e}")
elif use_example:
    oxide_df = pd.DataFrame(default_data, index=OXIDES)

st.subheader("Oxide Table (rows = oxides, columns = materials)")
oxide_df = st.data_editor(oxide_df, num_rows="fixed", use_container_width=True)

# --- Helper Functions ---
def bulk_from_frac(frac, oxide_matrix):
    frac = np.array(frac)
    if frac.sum() <= 0:
        frac = np.ones_like(frac)/len(frac)
    else:
        frac = frac/frac.sum()
    bulk = np.dot(frac, oxide_matrix)
    return dict(zip(OXIDES, bulk))

def compute_moduli(bulk):
    Si = bulk['SiO2']
    Al = bulk['Al2O3']
    Fe = bulk['Fe2O3']
    Ca = bulk['CaO']
    denom = 2.8*Si + 1.2*Al + 0.65*Fe
    LSF = (Ca/denom)*100 if denom>0 else 0
    SM = Si/(Al+Fe) if (Al+Fe)>0 else 0
    AM = Al/Fe if Fe>0 else 0
    return LSF, SM, AM

# --- Automatic Target Calculation ---
oxide_matrix = oxide_df.values.T
n_materials = oxide_matrix.shape[0]
equal_frac = np.ones(n_materials)/n_materials
bulk_auto = bulk_from_frac(equal_frac, oxide_matrix)
LSF_auto, SM_auto, AM_auto = compute_moduli(bulk_auto)

st.subheader("Automatic Targets (from equal-fraction mix)")
st.table(pd.DataFrame({"Target":["LSF","SM","AM"],"Value":[round(LSF_auto,2),round(SM_auto,3),round(AM_auto,3)]}))

# --- Target Overrides ---
st.sidebar.header("Target Overrides")
LSF_target = st.sidebar.number_input("LSF target", value=float(round(LSF_auto,2)))
SM_target = st.sidebar.number_input("SM target", value=float(round(SM_auto,3)))
AM_target = st.sidebar.number_input("AM target", value=float(round(AM_auto,3)))

# --- Conversion Factors ---
st.sidebar.header("Clinker Conversion Factors")
conv_factors = {}
for ox in OXIDES:
    conv_factors[ox] = st.sidebar.number_input(f"{ox} factor", value=1.0, format="%.4f")

# --- Material Bounds ---
st.sidebar.header("Material Fraction Bounds")
bounds = []
for m in oxide_df.columns:
    lo = st.sidebar.number_input(f"Lower bound {m}", min_value=0.0, max_value=1.0, value=0.0)
    hi = st.sidebar.number_input(f"Upper bound {m}", min_value=0.0, max_value=1.0, value=1.0)
    bounds.append((lo, hi))

# --- Optional Material Costs ---
st.sidebar.header("Optional Material Costs")
costs = [st.sidebar.number_input(f"Cost {m}", min_value=0.0, value=1.0) for m in oxide_df.columns]

# --- Optimization ---
st.subheader("Run Optimization")
penalty = st.number_input("Penalty for target deviation", value=1.0)
max_iter = st.number_input("Max iterations", value=500)

def objective(x):
    x = np.clip(x,0,1)
    if x.sum()>0:
        x=x/x.sum()
    bulk = bulk_from_frac(x, oxide_matrix)
    LSF_c, SM_c, AM_c = compute_moduli(bulk)
    err = ((LSF_c-LSF_target)/LSF_target)**2 + ((SM_c-SM_target)/SM_target)**2 + ((AM_c-AM_target)/AM_target)**2
    cost_term = np.dot(x, costs)/ (np.mean(costs)+1e-9)
    return penalty*err + 0.001*cost_term

run_opt = st.button("Run Optimization")

if run_opt:
    x0 = np.ones(n_materials)/n_materials
    res = minimize(objective, x0, method='SLSQP',
                   bounds=bounds,
                   constraints=({'type':'eq','fun':lambda x: np.sum(x)-1},),
                   options={'maxiter':int(max_iter)})
    if not res.success:
        st.warning("Optimizer did not converge: "+res.message)
    frac_opt = np.clip(res.x,0,1)
    frac_opt = frac_opt/frac_opt.sum()
    st.subheader("Optimized Material Fractions")
    st.table(pd.DataFrame({"Material":oxide_df.columns,"Fraction":frac_opt,"Percent":frac_opt*100}).set_index("Material"))

    # Achieved bulk oxides
    bulk_ach = bulk_from_frac(frac_opt, oxide_matrix)
    st.subheader("Achieved Bulk Oxides (wt%)")
    st.table(pd.DataFrame.from_dict(bulk_ach, orient='index', columns=['Wt%']))

    # Achieved moduli
    LSF_ach, SM_ach, AM_ach = compute_moduli(bulk_ach)
    st.markdown(f"**Achieved LSF:** {LSF_ach:.2f}  |  **SM:** {SM_ach:.3f}  |  **AM:** {AM_ach:.3f}")

    # Clinker oxides
    clinker_ox = {ox:bulk_ach[ox]*conv_factors[ox] for ox in OXIDES}
    st.subheader("Theoretical Clinker Oxides (after conversion factors)")
    st.table(pd.DataFrame.from_dict(clinker_ox, orient='index', columns=['Wt%']))

    # Clinker moduli
    LSF_cl, SM_cl, AM_cl = compute_moduli(clinker_ox)
    st.markdown(f"**Clinker LSF:** {LSF_cl:.2f}  |  **SM:** {SM_cl:.3f}  |  **AM:** {AM_cl:.3f}")

    # Bogue phases
    Ca = clinker_ox['CaO']
    Si = clinker_ox['SiO2']
    Al = clinker_ox['Al2O3']
    Fe = clinker_ox['Fe2O3']
    C3S = max(4.071*Ca - 7.600*Si - 6.718*Al - 1.430*Fe,0)
    C2S = max(2.867*Si - 0.7544*C3S,0)
    C3A = max(2.650*Al - 1.692*Fe,0)
    C4AF = max(3.043*Fe,0)
    phases = pd.Series({'C3S':C3S,'C2S':C2S,'C3A':C3A,'C4AF':C4AF})
    st.subheader("Bogue Phase Estimates (wt%) — approximate")
    st.table(phases.to_frame('Wt%'))

