# RF Impedance Matching Auto-Tuner — Implementation Plan

## Problem Statement
Build a desktop RF impedance matching auto-tuner (similar to QucsStudio / Keysight ADS / RFSim99) using Python + PyQt6 that:
- Imports TOUCHSTONE files (.s1p, .s2p, .s3p, .s4p)
- Auto-tunes per-port impedance matching networks (L / Pi / T topology) using capacitors & inductors
- Visualizes results on Smith Chart and S-parameter frequency plots (|S11|, |S21|, VSWR)

## Technology Stack
- **UI**: Python + PyQt6 (desktop GUI)
- **Math/Science**: numpy, scipy (scipy.optimize for auto-tuner), scikit-rf (touchstone parsing)
- **Plotting**: matplotlib (embedded in Qt via FigureCanvasQTAgg)
- **Topologies**: L-network, Pi-network, T-network
- **Optimizer**: scipy.optimize.minimize (Nelder-Mead / differential_evolution)
- **TOUCHSTONE**: S1P, S2P, S3P, S4P import

## Project Structure
```
rf_impedance_autopilot/
├── main.py                  # App entry point
├── requirements.txt         # Python dependencies
├── app/
│   ├── __init__.py
│   ├── main_window.py       # Main PyQt6 window, menu bar, layout
│   ├── smith_chart.py       # Smith Chart matplotlib widget
│   ├── sparams_plot.py      # S-param frequency plot widget (|S11|, |S21|, VSWR)
│   ├── touchstone.py        # TOUCHSTONE .snp parser (via scikit-rf)
│   ├── network_model.py     # L/Pi/T matching network ABCD matrix math
│   ├── optimizer.py         # scipy.optimize auto-tuner (per-port C/L search)
│   ├── port_panel.py        # Per-port tuning UI panel
│   └── utils.py             # Helpers: Z normalization, freq conversions
```

## Todos

### 1. Project scaffold
- Create requirements.txt, directory structure, __init__.py, main.py

### 2. TOUCHSTONE parser (touchstone.py)
- Load .s1p/.s2p/.s3p/.s4p using scikit-rf
- Expose frequency array and S-parameter matrix to the rest of the app
- Support RI, MA, DB formats (handled by scikit-rf automatically)
- Multi-port support: per-port access (S11, S22, S33, S44)

### 3. Matching network math (network_model.py)
- Implement ABCD matrix cascade for series/shunt L and C elements
- Build L-network (shunt-C + series-L, series-L + shunt-C variants)
- Build Pi-network (shunt-C + series-L + shunt-C)
- Build T-network (series-L + shunt-C + series-L)
- Compute resulting S-parameters from ABCD matrices

### 4. Optimizer (optimizer.py)
- Define cost function: |S11| minimization at target frequency (or band)
- Use scipy.optimize.differential_evolution for global search
- Support component value constraints (e.g., C: 0.1 pF – 1000 pF, L: 0.1 nH – 1000 nH)
- Return optimized C/L values and achieved |S11| / VSWR

### 5. Smith Chart widget (smith_chart.py)
- Matplotlib figure embedded in Qt
- Draw Smith Chart grid (constant R and X circles)
- Plot original impedance trajectory (from .snp)
- Overlay matched impedance trajectory (post-matching-network)
- Highlight target impedance (50Ω center)

### 6. S-parameter plot widget (sparams_plot.py)
- Matplotlib figure with 3 subplots: |S11| dB, |S21| dB, VSWR vs frequency
- Plot original and post-matching curves with distinct colors
- Frequency axis in MHz/GHz (auto-scaled)

### 7. Per-port tuning panel (port_panel.py)
- Dropdown: select active port (Port 1, 2, 3, 4)
- Dropdown: select topology (L-network, Pi-network, T-network)
- Inputs: target frequency, Z0 (default 50Ω)
- Button: "Auto-Tune" → triggers optimizer
- Results display: optimized C/L values, achieved |S11|, VSWR
- Manual sliders for C and L values (real-time preview)

### 8. Main window (main_window.py)
- Menu: File → Open Touchstone (.snp), Export Results
- Left panel: port panel + controls
- Right panel: Smith Chart + S-param plots (tabbed or split)
- Status bar: loaded file info, frequency range, port count

### 9. Integration & wiring
- Connect all signals/slots between panels and plots
- Ensure Smith Chart and S-param plots update on every parameter change
- Handle edge cases: missing S21 for 1-port files, multi-port display

### 10. Polish & testing
- Input validation (frequency, impedance)
- Error dialogs for malformed .snp files
- Keyboard shortcuts (Ctrl+O open, Ctrl+S export)
- README with usage instructions

## Key Design Decisions
- Use **scikit-rf** for TOUCHSTONE parsing to handle all edge cases and formats
- Use **ABCD matrix cascading** for network math (numerically stable)
- Optimizer target: minimize |Γ| (reflection coefficient magnitude) at selected port
- Default reference impedance Z0 = 50Ω (user-configurable)
- Component E-series rounding optional (display nearest E12/E24 value)
