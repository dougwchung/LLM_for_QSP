"""
Teriparatide 30-Day QSP Simulation (Peterson & Riggs, 2010)
"Physiological Failure" Scenario Analysis

This script automatically downloads the Peterson 2010 integrated calcium 
homeostasis model, parses the XML, repairs the PK absorption artifact, 
simulates 5 physiological failure scenarios, and generates a combined figure.
"""

import os
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import ast

# =========================================================
# 1. USER CONFIGURATION & DOSING SETTINGS
# =========================================================
DOSE_MCG = 20.0       # Dose amount in micrograms (mcg)
DOSE_INTERVAL = 24    # Hours between doses (24 = Once Daily / QD)
SIM_DAYS = 30         # Total duration of simulation in days

# Toggle this to True if you want to output the explicit J-flux and ODE 
# mathematical equations to your console during compilation.
PRINT_GENERATED_ODE = False  

# =========================================================
# 2. FETCH MODEL FROM EMBL-EBI BIOMODELS
# =========================================================
xml_url = "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000613.2?filename=BIOMD0000000613_url.xml"
xml_file = "BIOMD0000000613_url.xml"

if not os.path.exists(xml_file):
    print("Downloading Peterson 2010 model XML from BioModels...")
    urllib.request.urlretrieve(xml_url, xml_file)
else:
    print("Found local XML model file.")

# =========================================================
# 3. PARSE XML & EXTRACT SBML EQUATIONS
# =========================================================
print("Parsing XML and extracting J-flux assignments...")
tree = ET.parse(xml_file)
root = tree.getroot()

def strip_ns(tag): return tag.split('}')[-1]

def parse_math(el):
    """Recursively translates MathML into raw Python equations."""
    tag = strip_ns(el.tag)
    if tag == 'math': return parse_math(el[0])
    elif tag == 'ci': return el.text.strip()
    elif tag == 'cn':
        res = el.text or ""
        for c in el:
            if strip_ns(c.tag) == 'sep': res += 'e'
            res += c.tail or ""
        return res.strip().replace(" ", "")
    elif tag == 'apply':
        op = strip_ns(el[0].tag)
        args = [parse_math(c) for c in el[1:]]
        if op == 'times': return '(' + ' * '.join(args) + ')'
        if op == 'divide': return f'({args[0]} / {args[1]})'
        if op == 'plus': return '(' + ' + '.join(args) + ')'
        if op == 'minus':
            if len(args) == 1: return f'(-{args[0]})'
            return f'({args[0]} - {args[1]})'
        if op == 'power': return f'({args[0]} ** {args[1]})'
        if op == 'exp': return f'np.exp({args[0]})'
        if op == 'ln': return f'np.log({args[0]})'
        if op == 'log': return f'np.log10({args[0]})'
        if op == 'root': return f'np.sqrt({args[0]})'
        if op in ('and', 'or'):
            op_str = ' and ' if op == 'and' else ' or '
            return '(' + op_str.join(args) + ')'
        if op in ('eq', 'neq', 'lt', 'gt', 'leq', 'geq'):
            sym = {'eq':'==', 'neq':'!=', 'lt':'<', 'gt':'>', 'leq':'<=', 'geq':'>='}[op]
            return f'({args[0]} {sym} {args[1]})'
        raise ValueError(f"Unknown op {op}")
    elif tag == 'piecewise':
        pieces = []
        otherwise = "0"
        for child in el:
            ctag = strip_ns(child.tag)
            if ctag == 'piece':
                val = parse_math(child[0])
                cond = parse_math(child[1])
                pieces.append((cond, val))
            elif ctag == 'otherwise':
                otherwise = parse_math(child[0])
        expr = otherwise
        for cond, val in reversed(pieces):
            expr = f"(({val}) if ({cond}) else ({expr}))"
        return expr
    elif tag == 'csymbol':
        if el.text and 'time' in el.text: return 't'
        return el.text.strip()
    else:
        raise ValueError(f"Unknown tag {tag}")

species, initial_values, params, rules = [], {}, {}, {}
for sp in root.iter('{http://www.sbml.org/sbml/level3/version1/core}species'):
    id_ = sp.attrib['id']
    species.append(id_)
    if 'initialConcentration' in sp.attrib: initial_values[id_] = float(sp.attrib['initialConcentration'])
    elif 'initialAmount' in sp.attrib: initial_values[id_] = float(sp.attrib['initialAmount'])
    else: initial_values[id_] = 0.0

for p in root.iter('{http://www.sbml.org/sbml/level3/version1/core}parameter'):
    if 'value' in p.attrib: params[p.attrib['id']] = float(p.attrib['value'])
    else: params[p.attrib['id']] = 0.0

for ar in root.iter('{http://www.sbml.org/sbml/level3/version1/core}assignmentRule'):
    rules[ar.attrib['variable']] = parse_math(ar.find('{http://www.w3.org/1998/Math/MathML}math'))

odes = {s: [] for s in species}
for rxn in root.iter('{http://www.sbml.org/sbml/level3/version1/core}reaction'):
    rxn_id = rxn.attrib['id']
    rate_var = f"rxn_{rxn_id}"
    rules[rate_var] = parse_math(rxn.find('./{http://www.sbml.org/sbml/level3/version1/core}kineticLaw/{http://www.w3.org/1998/Math/MathML}math'))
    for react in rxn.find('./{http://www.sbml.org/sbml/level3/version1/core}listOfReactants') or []:
        odes[react.attrib['species']].append(f"-({react.attrib.get('stoichiometry', '1')}) * {rate_var}")
    for prod in rxn.find('./{http://www.sbml.org/sbml/level3/version1/core}listOfProducts') or []:
        odes[prod.attrib['species']].append(f"+({prod.attrib.get('stoichiometry', '1')}) * {rate_var}")

# =========================================================
# 4. REPAIR PHARMACOKINETICS (PK) ARTIFACT
# The original XML leaves the SC absorption parameter unlinked.
# We map it correctly to recreate the intermittent anabolic spike.
# =========================================================
params['TERIKA'] = 16.4 # hr-1 (Absorption rate constant)
rules['TERIPK'] = '(TERIKA * TERISC) / V1' # Flux entering Central Compartment
odes['TERISC'] = ['-TERIKA * TERISC'] # Subcutaneous depot depletion

init_rules = {}
for ia in root.iter('{http://www.sbml.org/sbml/level3/version1/core}initialAssignment'):
    init_rules[ia.attrib['symbol']] = parse_math(ia.find('{http://www.w3.org/1998/Math/MathML}math'))

# Dynamic Topological Sort (Resolves J-Flux Dependencies)
def get_deps(expr):
    try: tree = ast.parse(expr, mode='eval')
    except: return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

sorted_rules, visited = [], set()
def visit(var, stack):
    if var in visited or var in stack: return
    stack.add(var)
    if var in rules:
        for dep in get_deps(rules[var]):
            if dep in rules: visit(dep, stack)
        sorted_rules.append((var, rules[var]))
    stack.remove(var); visited.add(var)

for var in rules: visit(var, set())

# Construct Python Executable ODE Block
func_code = ["def peterson_full(t, y, p):"]
func_code.append(f"    {', '.join(species)} = y")
for k in params.keys(): func_code.append(f"    {k} = p['{k}']")
for var, expr in sorted_rules: func_code.append(f"    {var} = {expr}")
func_code.append("    dydt = []")
for sp in species:
    if odes[sp]: func_code.append(f"    dydt.append({' '.join(odes[sp])})")
    else: func_code.append(f"    dydt.append(0.0)")
func_code.append("    return dydt")

if PRINT_GENERATED_ODE:
    print("\n--- FULL GENERATED ODE & J-FLUX EQUATIONS ---")
    print("\n".join(func_code))
    print("---------------------------------------------\n")

exec("\n".join(func_code), globals())

# =========================================================
# 5. DEFINE PHYSIOLOGICAL FAILURE SCENARIOS
# =========================================================
def get_scenario_config(name, p_base):
    """Perturbs specific model parameters to reflect pathophysiology."""
    p = p_base.copy()
    ir = init_rules.copy()
    
    if name == 'S1: Severe SBS': 
        # Malabsorption: Decrease dietary calcium intake by 85%
        ir['OralCa'] = f"({ir['OralCa']}) * 0.15"
    elif name == 'S2: VDR Resistance': 
        # VDR Mut: Decrease max calcitriol-dependent absorption fraction
        p['T81'] *= 0.20
    elif name == 'S3: Stage 5 CKD': 
        # Renal Failure: GFR drops below 15 mL/min (0.9 L/hr)
        ir['GFR'] = "0.9"
    elif name == 'S4: 1-alpha Hydrox Def': 
        # VDDR-1: Kidney fails to produce 1-alpha hydroxylase (active Vit D)
        p['T65'] *= 0.05
    elif name == 'S5: Severe RA':
        # Autoimmune: Massive constitutive overproduction of RANKL
        ir['RANKL0'] = f"({ir['RANKL0']}) * 5.0"
        ir['RNKL0'] = f"({ir['RNKL0']}) * 5.0"
    
    # Evaluate assignments dynamically
    ns = dict(p); ns.update(initial_values); ns['np'] = np
    for _ in range(10): # Iterative resolution
        for var, expr in ir.items():
            try: ns[var] = eval(expr, {"np": np}, ns)
            except: pass
    for k in p.keys():
        if k in ns: p[k] = ns[k]
        
    return np.array([ns[sp] for sp in species]), p

# =========================================================
# 6. SIMULATION ENGINE
# =========================================================
def simulate_treatment(y0, p_dict, days=SIM_DAYS, dose_mcg=DOSE_MCG, interval=DOSE_INTERVAL, give_dose=True):
    y = y0.copy()
    idx_TERISC = species.index('TERISC')
    
    # Convert mcg dose to pmol based on Teriparatide molecular weight (4117.8 g/mol)
    dose_pmol = (dose_mcg * 1e6) / 4117.8
    
    t_out, y_out = [], []
    print(f"  -> Simulating {'Drug' if give_dose else 'Placebo'}...")
    
    for curr_interval in range(int((days * 24) / interval)):
        t_start = curr_interval * interval
        t_end = (curr_interval + 1) * interval
        
        # Administer Subcutaneous Dose
        if give_dose: y[idx_TERISC] += dose_pmol
        
        # High resolution sampling to catch rapid PK spike
        t_eval = np.linspace(t_start, t_end, 50)
        sol = solve_ivp(peterson_full, (t_start, t_end), y, args=(p_dict,), method='LSODA', t_eval=t_eval)
        
        if curr_interval == 0:
            t_out.append(sol.t); y_out.append(sol.y)
        else:
            t_out.append(sol.t[1:]); y_out.append(sol.y[:, 1:])
            
        y = sol.y[:, -1].copy()
        
    return np.concatenate(t_out), np.concatenate(y_out, axis=1)

# Run All Scenarios
scenarios = ['Baseline (Healthy)', 'S1: Severe SBS', 'S2: VDR Resistance', 
             'S3: Stage 5 CKD', 'S4: 1-alpha Hydrox Def', 'S5: Severe RA']
results = {}

print("\nStarting Simulation Protocol...")
for name in scenarios:
    print(f"Running Scenario: {name}")
    y0_d, p_d = get_scenario_config(name, params)
    t_d, y_d = simulate_treatment(y0_d, p_d, give_dose=True)
    t_p, y_p = simulate_treatment(y0_d, p_d, give_dose=False)
    results[name] = {'t': t_d, 'y_drug': y_d, 'y_pbo': y_p}

# =========================================================
# 7. GENERATE COMBINED FIGURE
# =========================================================
print("\nGenerating Figure...")
idx_Qbone = species.index('Qbone')
idx_ROB1 = species.index('ROB1')

fig = plt.figure(figsize=(14, 6))

# Panel A: ROB1 Dynamics
ax1 = plt.subplot(1, 2, 1)
res = results['Baseline (Healthy)']
ax1.plot(res['t']/24, res['y_drug'][idx_ROB1], label=f'Teriparatide {DOSE_MCG}mcg', color='darkgreen', lw=2)
ax1.plot(res['t']/24, res['y_pbo'][idx_ROB1], label='Placebo', color='gray', ls='--')
ax1.set_title('Panel A: Responding Osteoblast (ROB1) Dynamics', fontweight='bold', fontsize=12)
ax1.set_xlabel('Time (Days)', fontsize=10)
ax1.set_ylabel('ROB1 Pool Concentration (Baseline)', fontsize=10)
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3)

# Panel B: Forest Plot of Efficacy
ax2 = plt.subplot(1, 2, 2)
effects = []
for name in scenarios:
    q_d = results[name]['y_drug'][idx_Qbone][-1]
    q_p = results[name]['y_pbo'][idx_Qbone][-1]
    effects.append(((q_d - q_p) / q_p) * 100)

y_pos = np.arange(len(scenarios))
ax2.barh(y_pos, effects, align='center', color=['blue'] + ['red']*5, alpha=0.8)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(scenarios, fontweight='bold', fontsize=9)
ax2.invert_yaxis()
ax2.axvline(x=0, color='black', lw=1.5, ls='--')
ax2.set_xlabel(f'{SIM_DAYS}-Day Net Efficacy: Δ% Qbone (Drug vs Placebo)', fontsize=10)
ax2.set_title('Panel B: Net Efficacy Across Failure Scenarios', fontweight='bold', fontsize=12)
ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('ACoP_Combined_Figure_Final.png', dpi=300)
print("Execution Complete! Figure saved as 'ACoP_Combined_Figure_Final.png'")